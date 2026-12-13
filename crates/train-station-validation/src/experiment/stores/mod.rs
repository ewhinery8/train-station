//! Runtime-local streaming-store alternatives for the frozen rotating-slot experiment.

use train_station::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelFeature, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::kernels::{AddCpuSseKernel, CopyKernel};
use train_station::operation::OperationIdentity;
use train_station::runtime::{CPU_DEVICE, Provider as ProviderContract, ProviderIdentity};
use train_station::{F32_DTYPE, RuntimeBuilder, TensorError};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct Provider;

impl ProviderContract for Provider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        for (operation, name, add) in [
            ("add", "arm_add_stream", true),
            ("copy_f32", "arm_copy_stream", false),
        ] {
            builder.register_kernel_with_features(
                KernelSpec {
                    operation: OperationIdentity {
                        name: operation,
                        version: "1.0.0",
                    },
                    identity: KernelIdentity {
                        name,
                        version: "1.0.0",
                    },
                    priority: 100,
                    provider: ProviderIdentity::of::<Self>("1.0.0"),
                },
                Streaming(add),
                &[KernelFeature::new("sse2")],
            )?;
        }

        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Streaming(bool);

// SAFETY: eligibility proves packed CPU F32 input/output extents; run retains every
// input, writes only exclusive output, and fences issuer-thread streaming stores before Ready.
unsafe impl Kernel for Streaming {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        let count = if self.0 { 2 } else { 1 };
        signature.inputs.len() == count
            && signature.outputs.len() == 1
            && available()
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity()
                        && spec.device == CPU_DEVICE
                        && spec.layout.is_contiguous()
                        && spec.layout.element_stride() == 4
                        && spec.shape() == signature.outputs[0].shape()
                })
    }

    fn configurations(&self, attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        if self.0 {
            AddCpuSseKernel.configurations(attributes, query)
        } else {
            CopyKernel::<4, 1>.configurations(attributes, query)
        }
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let left = call.inputs()[0];
        let right = call.inputs()[usize::from(self.0)];
        let output = &mut call.outputs()[0];
        let count = output.spec().layout.numel();
        let left = left
            .as_ptr()
            .wrapping_add(left.spec().layout.byte_offset())
            .cast::<f32>();
        let right = right
            .as_ptr()
            .wrapping_add(right.spec().layout.byte_offset())
            .cast::<f32>();
        let destination = output
            .as_mut_ptr()
            .wrapping_add(output.spec().layout.byte_offset())
            .cast::<f32>();

        let pointers = Pointers(left, right, destination);
        let workers = call
            .configuration()
            .map_or(1, |configuration| configuration.workers()) as usize;

        let run = |rank| {
            let (start, end) = partition(count, rank, workers);
            // Capture the complete audited address bundle, not its raw pointer fields.
            #[allow(clippy::redundant_locals)]
            let pointers = pointers;
            // SAFETY: ranks own disjoint cache-line chunks. Every rank fences
            // its own streaming stores before this joined invocation publishes Ready.
            unsafe {
                store(self.0, pointers.offset(start), end - start);
            }
        };

        if workers == 1 {
            run(0);
        } else {
            call.run_ranked(workers, run)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Pointers(*const f32, *const f32, *mut f32);
// SAFETY: the owning KernelCall retains initialized immutable sources and the
// exclusive output. run partitions the output into disjoint joined rank ranges.
unsafe impl Sync for Pointers {}

impl Pointers {
    #[inline]
    const fn offset(self, index: usize) -> (*const f32, *const f32, *mut f32) {
        (
            self.0.wrapping_add(index),
            self.1.wrapping_add(index),
            self.2.wrapping_add(index),
        )
    }
}

fn partition(count: usize, rank: usize, workers: usize) -> (usize, usize) {
    let lines = count.div_ceil(16);
    let base = lines / workers;
    let extra = lines % workers;
    let first = base * rank + rank.min(extra);
    let last = first + base + usize::from(rank < extra);
    ((first * 16).min(count), (last * 16).min(count))
}

#[inline]
fn available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("sse2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Receipt {
    vectors: usize,
    fenced: bool,
}

/// # Safety
/// Sources cover `count` initialized F32 values; the destination covers `count`
/// exclusively writable F32 slots and does not overlap either source.
unsafe fn store(add: bool, pointers: (*const f32, *const f32, *mut f32), count: usize) -> Receipt {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: host SSE2 is established and caller owns the admitted pointer extents.
        return unsafe { streamed(add, pointers, count) };
    }

    // SAFETY: caller's pointer contract covers exactly count initialized inputs and outputs.
    unsafe {
        ordinary(add, pointers, 0..count);
    }

    Receipt {
        vectors: 0,
        fenced: false,
    }
}

#[inline]
pub(crate) fn scalar_add(left: f32, right: f32) -> f32 {
    if left.is_nan() {
        f32::from_bits(left.to_bits() | 0x0040_0000)
    } else if right.is_nan() {
        f32::from_bits(right.to_bits() | 0x0040_0000)
    } else {
        let result = left + right;
        if result.is_nan() {
            f32::from_bits(0xffc0_0000)
        } else {
            result
        }
    }
}

/// # Safety
/// Every index in `range` is within both initialized sources and the exclusive,
/// nonoverlapping writable destination. Byte alignment is sufficient.
unsafe fn ordinary(
    add: bool,
    (left, right, output): (*const f32, *const f32, *mut f32),
    range: std::ops::Range<usize>,
) {
    for index in range {
        // SAFETY: the caller proves all indices inside the initialized source and exclusive destination.
        unsafe {
            let value = left.add(index).read_unaligned();
            let value = if add {
                scalar_add(value, right.add(index).read_unaligned())
            } else {
                value
            };
            output.add(index).write_unaligned(value);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
/// # Safety
/// The host supports SSE2. Sources cover `count` initialized F32 values and the
/// nonoverlapping destination covers `count` exclusively writable F32 slots.
unsafe fn streamed(
    add: bool,
    pointers: (*const f32, *const f32, *mut f32),
    count: usize,
) -> Receipt {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_castsi128_ps, _mm_cmpunord_ps, _mm_loadu_ps,
        _mm_or_ps, _mm_set1_epi32, _mm_sfence, _mm_stream_ps,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_castsi128_ps, _mm_cmpunord_ps, _mm_loadu_ps,
        _mm_or_ps, _mm_set1_epi32, _mm_sfence, _mm_stream_ps,
    };

    let (left, right, output) = pointers;
    let address = output as usize;

    if !address.is_multiple_of(4) {
        // SAFETY: unaligned destination is covered by ordinary byte-safe element stores.
        unsafe {
            ordinary(add, pointers, 0..count);
        }
        return Receipt {
            vectors: 0,
            fenced: false,
        };
    }

    let prefix = ((16 - (address & 15)) & 15) / 4;
    let prefix = prefix.min(count);
    let end = prefix + (count - prefix) / 4 * 4;

    // SAFETY: scalar prefix ends within the output; vector loads/stores cover only
    // complete live groups and destination is aligned to 16 bytes at every group.
    unsafe {
        ordinary(add, pointers, 0..prefix);
        for index in (prefix..end).step_by(4) {
            let left = _mm_loadu_ps(left.add(index));
            let value = if add {
                let right = _mm_loadu_ps(right.add(index));
                let raw = _mm_add_ps(left, right);
                let left_nan = _mm_cmpunord_ps(left, left);
                let right_nan = _mm_cmpunord_ps(right, right);
                let raw_nan = _mm_cmpunord_ps(raw, raw);
                let quiet = _mm_castsi128_ps(_mm_set1_epi32(0x0040_0000));
                let canonical = _mm_castsi128_ps(_mm_set1_epi32(0xffc0_0000u32 as i32));
                let raw = _mm_or_ps(_mm_and_ps(raw_nan, canonical), _mm_andnot_ps(raw_nan, raw));
                let right = _mm_or_ps(
                    _mm_and_ps(right_nan, _mm_or_ps(right, quiet)),
                    _mm_andnot_ps(right_nan, raw),
                );
                _mm_or_ps(
                    _mm_and_ps(left_nan, _mm_or_ps(left, quiet)),
                    _mm_andnot_ps(left_nan, right),
                )
            } else {
                left
            };
            _mm_stream_ps(output.add(index), value);
        }
        if end > prefix {
            _mm_sfence();
        }
        ordinary(add, pointers, end..count);
    }

    Receipt {
        vectors: (end - prefix) / 4,
        fenced: end > prefix,
    }
}

#[cfg(test)]
mod tests;
