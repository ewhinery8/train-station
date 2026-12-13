//! One statistics input pass and direct wide-normalized affine publication.

use std::mem::MaybeUninit;

use crate::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::{BLOCK_F64, LANES_F64, reduce_blocks, strided_block_f64};
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes, WideLanes, WideUnary};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::online_statistics::{Moments, moments, moments_packed};
use crate::ops::shared::row_walk::{SyncOut, for_output_rows};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::ReadSpan;

#[derive(Clone, Copy)]
struct Outputs {
    value: *mut u8,
    statistics: *mut u8,
}
// SAFETY: the call joins before both exclusive output allocations can retire.
unsafe impl Send for Outputs {}
// SAFETY: ranks own disjoint rows of both outputs.
unsafe impl Sync for Outputs {}

impl Outputs {
    fn statistics(self, row: usize, (mean, rstd): (f64, f64)) {
        // SAFETY: inference allocated two exclusive F64 slots for this row.
        unsafe {
            self.statistics.cast::<f64>().add(row * 2).write(mean);
            self.statistics.cast::<f64>().add(row * 2 + 1).write(rstd);
        }
    }
}

pub(in crate::ops::shared) fn run(
    attributes: &Normalization,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let layout = call.inputs()[0].spec().layout;
    let input = ReadSpan::new(call.inputs()[0].as_ptr(), layout);
    let weight = attributes
        .weight
        .then(|| ReadSpan::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout));
    let bias = attributes.bias.then(|| {
        let ordinal = 1 + usize::from(attributes.weight);
        ReadSpan::new(
            call.inputs()[ordinal].as_ptr(),
            call.inputs()[ordinal].spec().layout,
        )
    });

    let rows = call.outputs()[1].spec().layout.shape()[0];
    let outputs = Outputs {
        value: call.outputs()[0].as_mut_ptr(),
        statistics: call.outputs()[1].as_mut_ptr(),
    };

    let extent = attributes.extent;
    let masked = call.configuration().is_some_and(|configuration| {
        configuration.tail() == crate::kernel::TailStrategy::MaskedEdge
    });
    // A strided F32 input whose rows walk one axis: each row is copied once to a packed row,
    // which runs the lanes the runtime allows whichever kernel was selected.
    let stride = (!input.is_packed()
        && attributes.shape.as_slice().len() == 1
        && layout.element_stride() == 4)
        .then(|| layout.byte_strides()[layout.rank() - 1]);
    let isa = if stride.is_some() {
        isa.or_else(|| call.cpu_features().preferred_isa())
    } else {
        isa
    };
    let packed_affine =
        weight.is_none_or(|weight| weight.is_packed()) && bias.is_none_or(|bias| bias.is_packed());

    for_output_rows(call, rows, |row| {
        let mut scratch = Scratch {
            stack: [MaybeUninit::uninit(); GATHER],
            heap: Vec::new(),
        };
        let source = if input.is_packed() {
            Some(input.pointer_at(row * extent))
        } else {
            // SAFETY: the row's `extent` elements lie `stride` bytes apart from its first.
            stride.map(|stride| unsafe {
                scratch.gather(input.address(row * extent), (stride, extent))
            })
        };
        let load = |index: usize| match source {
            // SAFETY: the packed or gathered row holds `extent` initialized values.
            Some(source) => unsafe { source.add(index).read_unaligned() },
            None => input.get(row * extent + index),
        };

        let (mean, variance) = row_statistics(attributes, isa, (source, &load));
        let rstd = 1.0 / (variance + attributes.epsilon()).sqrt();
        outputs.statistics(row, (mean, rstd));

        let output = SyncOut::new(outputs.value);
        if let (Some(source), true) = (source, packed_affine) {
            let affine = Affine {
                source,
                weight,
                bias,
                output,
                destination: outputs.value,
                extent,
                mean,
                rstd,
                row,
                masked,
            };
            packed(affine, isa);
        } else {
            for index in 0..extent {
                let mut value = normalize(load(index), mean, rstd);
                if let Some(weight) = weight {
                    value *= weight.get(index);
                }
                if let Some(bias) = bias {
                    value += bias.get(index);
                }
                output.store(0, row * extent + index, canonical_nan(value));
            }
        }
    })?;

    Ok(KernelOutcome::Ready)
}

/// Mean and variance of one row. `source` is its packed or gathered row, when there is one,
/// and `load` reads any element.
fn row_statistics(
    attributes: &Normalization,
    isa: Option<Isa>,
    (source, load): (Option<*const f32>, impl Fn(usize) -> f32),
) -> (f64, f64) {
    let extent = attributes.extent;

    match attributes.kind {
        NormalizationKind::Layer => {
            let statistics = match source {
                // SAFETY: the row holds `extent` initialized values, and the kernel's guard or
                // the runtime's features proved the ISA.
                Some(source) if extent >= LANES_F64 => unsafe {
                    packed_moments(isa, source, extent)
                },
                // A row shorter than one lane row has nothing to vectorize.
                _ => moments(extent, load),
            };
            (statistics.mean(), statistics.variance())
        }
        NormalizationKind::Rms => {
            let squares = reduce_blocks((0, extent.div_ceil(BLOCK_F64)), |block| {
                strided_block_f64(extent, block, |index| {
                    let value = f64::from(load(index));
                    value * value
                })
            });
            (0.0, squares / extent as f64)
        }
    }
}

/// Rows up to this many elements gather on the stack; longer rows use one heap row.
const GATHER: usize = 1024;

/// The packed copy of one strided row.
struct Scratch {
    stack: [MaybeUninit<f32>; GATHER],
    heap: Vec<f32>,
}

impl Scratch {
    /// Copies `count` F32 values `stride` bytes apart, starting at `base`, into a packed row.
    ///
    /// # Safety
    /// `base` addresses the first of `count` initialized values `stride` bytes apart.
    unsafe fn gather(&mut self, base: *const u8, (stride, count): (isize, usize)) -> *const f32 {
        let packed = if count <= GATHER {
            self.stack.as_mut_ptr().cast::<f32>()
        } else {
            self.heap.reserve_exact(count);
            self.heap.as_mut_ptr()
        };
        for index in 0..count {
            // SAFETY: the caller proved the strided source, and the packed row holds `count`
            // exclusive slots.
            unsafe {
                let value = base
                    .wrapping_offset(stride.wrapping_mul(index as isize))
                    .cast::<f32>()
                    .read_unaligned();
                packed.add(index).write(value);
            }
        }

        packed.cast_const()
    }
}

/// Layer statistics of one packed row, with the lane rows compiled for the kernel's ISA.
///
/// # Safety
/// `values` addresses `count` initialized F32 values, and the host supports `isa`.
unsafe fn packed_moments(isa: Option<Isa>, values: *const f32, count: usize) -> Moments {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match isa {
        // SAFETY: the caller proved AVX-512F and the span.
        Some(Isa::Avx512) => return unsafe { moments_avx512(values, count) },
        // SAFETY: the caller proved AVX2 and the span.
        Some(Isa::Avx2) => return unsafe { moments_avx2(values, count) },
        Some(Isa::Sse) | None => (),
    }
    let _ = isa;
    // SAFETY: the caller proved the span; this body needs no optional ISA.
    unsafe { moments_packed(values, count) }
}

/// # Safety
/// The host supports AVX2. `values` addresses `count` initialized F32 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn moments_avx2(values: *const f32, count: usize) -> Moments {
    // SAFETY: the caller proved the span.
    unsafe { moments_packed(values, count) }
}

/// # Safety
/// The host supports AVX-512F. `values` addresses `count` initialized F32 values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn moments_avx512(values: *const f32, count: usize) -> Moments {
    // SAFETY: the caller proved the span.
    unsafe { moments_packed(values, count) }
}

#[inline]
pub(in crate::ops::shared) fn normalize(value: f32, mean: f64, rstd: f64) -> f32 {
    ((f64::from(value) - mean) * rstd) as f32
}

#[inline]
pub(in crate::ops::shared) fn canonical_nan(value: f32) -> f32 {
    if value.is_nan() { f32::NAN } else { value }
}

#[derive(Clone, Copy)]
struct Affine<'a> {
    /// The packed row: `extent` initialized values.
    source: *const f32,
    weight: Option<ReadSpan<'a, f32>>,
    bias: Option<ReadSpan<'a, f32>>,
    output: SyncOut,
    destination: *mut u8,
    extent: usize,
    mean: f64,
    rstd: f64,
    row: usize,
    masked: bool,
}

#[derive(Clone, Copy)]
struct Normalize {
    mean: f64,
    rstd: f64,
}

impl WideUnary for Normalize {
    #[inline(always)]
    fn apply<W: WideLanes>(self, value: W) -> W {
        value.sub(W::splat(self.mean)).mul(W::splat(self.rstd))
    }
}

fn packed(affine: Affine<'_>, isa: Option<Isa>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match isa {
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Avx512) => return unsafe { avx512(affine) },
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Avx2) => return unsafe { avx2(affine) },
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Sse) => return unsafe { sse(affine) },
        None => (),
    }
    let _ = isa;
    // SAFETY: packed spans cover the row and scalar execution needs no optional ISA.
    unsafe { affine_row::<F32x1>(affine) }
}

/// # Safety
/// `affine` addresses an initialized packed input row, any weight and bias spans, and an exclusive
/// output row of `affine.extent` elements at row `affine.row`; the host supports the ISA of `L`.
#[inline(always)]
unsafe fn affine_row<L: Lanes>(affine: Affine<'_>) {
    let input = affine.source;
    let body = Normalize {
        mean: affine.mean,
        rstd: affine.rstd,
    };

    let mut index = 0;
    while index + L::WIDTH <= affine.extent {
        // SAFETY: the packed source and optional parameter spans cover this whole vector.
        let mut value = unsafe { L::load(input.add(index)) }.map_wide(body);
        if let Some(weight) = affine.weight {
            // SAFETY: the parameter's checked normalized extent covers this vector.
            value = value.mul(unsafe { L::load(weight.pointer_at(index)) });
        }
        if let Some(bias) = affine.bias {
            // SAFETY: the parameter's checked normalized extent covers this vector.
            value = value.add(unsafe { L::load(bias.pointer_at(index)) });
        }

        value = L::select(value.cmpeq(value), value, L::splat(f32::NAN));
        // SAFETY: this row owns the complete vector in the packed F32 destination.
        unsafe {
            value.store(
                affine
                    .destination
                    .cast::<f32>()
                    .add(affine.row * affine.extent + index),
            )
        };

        index += L::WIDTH;
    }

    if affine.masked && index < affine.extent {
        let mask = L::Mask::first_n(affine.extent - index);
        // SAFETY: the mask admits exactly the initialized remaining source elements.
        let mut value = unsafe { L::load_masked(input.add(index), mask) }.map_wide(body);
        if let Some(weight) = affine.weight {
            // SAFETY: normalized parameter extent covers every active tail lane.
            value = value.mul(unsafe { L::load_masked(weight.pointer_at(index), mask) });
        }
        if let Some(bias) = affine.bias {
            // SAFETY: normalized parameter extent covers every active tail lane.
            value = value.add(unsafe { L::load_masked(bias.pointer_at(index), mask) });
        }

        value = L::select(value.cmpeq(value), value, L::splat(f32::NAN));
        // SAFETY: the exact remaining mask writes only this row's exclusive destination.
        unsafe {
            value.store_masked(
                affine
                    .destination
                    .cast::<f32>()
                    .add(affine.row * affine.extent + index),
                mask,
            )
        };

        return;
    }

    for index in index..affine.extent {
        // SAFETY: the packed row holds `extent` initialized values.
        let value = unsafe { input.add(index).read_unaligned() };
        let mut value = normalize(value, affine.mean, affine.rstd);

        if let Some(weight) = affine.weight {
            value *= weight.get(index);
        }
        if let Some(bias) = affine.bias {
            value += bias.get(index);
        }

        affine
            .output
            .store(0, affine.row * affine.extent + index, canonical_nan(value));
    }
}

/// # Safety
/// The host supports SSE2.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse(affine: Affine<'_>) {
    // SAFETY: caller proved SSE2 and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x4>(affine) }
}

/// # Safety
/// The host supports AVX2.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(affine: Affine<'_>) {
    // SAFETY: caller proved AVX2 and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x8>(affine) }
}

/// # Safety
/// The host supports AVX-512F.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512(affine: Affine<'_>) {
    // SAFETY: caller proved AVX-512F and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x16>(affine) }
}
