//! CPU kernels for `cast`: one kernel per direction and ISA over packed contiguous
//! destinations. A packed source runs the vector body, split across a team by bytes; any
//! other source layout is walked serially in logical order.

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, Kernel, KernelCall, KernelConfiguration,
    KernelOutcome, KernelSignature, LiveSpan, TailStrategy, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::layout::visit_logical_offsets;
use crate::ops::cast::convert::{Body, Direction, convert_range, narrow, widen};
use crate::ops::shared::drivers::run::isa_lane;
use crate::ops::shared::simd::Isa;
use crate::runtime::CPU_DEVICE;

/// Cast kernel for one direction on one instruction set: `WIDEN` is `f32` to `f64`,
/// `ISA` is 0 scalar, 1 SSE2, 2 AVX2, 3 AVX-512F.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CastCpuKernel<const WIDEN: bool, const ISA: u8>;

impl<const WIDEN: bool, const ISA: u8> CastCpuKernel<WIDEN, ISA> {
    const ISA_TAG: Option<Isa> = match ISA {
        0 => None,
        1 => Some(Isa::Sse),
        2 => Some(Isa::Avx2),
        3 => Some(Isa::Avx512),
        _ => panic!("cast kernel ISA tag is 0..=3"),
    };
    const BODY: Body = match ISA {
        0 => Body::Scalar,
        1 => Body::Sse,
        2 => Body::Avx2,
        _ => Body::Avx512,
    };
    const DIRECTION: Direction = if WIDEN {
        Direction::Widen
    } else {
        Direction::Narrow
    };
    const SOURCE_BYTES: usize = if WIDEN { 4 } else { 8 };
    const DESTINATION_BYTES: usize = if WIDEN { 8 } else { 4 };
}

// SAFETY: `supports` admits one input and one packed fresh output of the named dtypes with
// equal element counts; the output is exclusively written; ISA bodies are host gated.
unsafe impl<const WIDEN: bool, const ISA: u8> Kernel for CastCpuKernel<WIDEN, ISA> {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let (source, destination) = if WIDEN {
            (&F32_DTYPE, &F64_DTYPE)
        } else {
            (&F64_DTYPE, &F32_DTYPE)
        };

        inputs.len() == 1
            && outputs.len() == 1
            && inputs[0].dtype == source.identity()
            && outputs[0].dtype == destination.identity()
            && inputs[0].device == CPU_DEVICE
            && outputs[0].device == CPU_DEVICE
            && inputs[0].layout.element_stride() == source.element_stride()
            && outputs[0].layout.element_stride() == destination.element_stride()
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && inputs[0].shape() == outputs[0].shape()
            && Isa::optional_available(Self::ISA_TAG)
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        let input = signature.inputs[0].layout;
        let packed = input.is_contiguous();
        let (_, cache_bytes, issued_bytes) = signature_access(signature);
        let logical_bytes = (input.numel() as u64)
            .saturating_mul((Self::SOURCE_BYTES + Self::DESTINATION_BYTES) as u64);

        elementwise_candidates(ElementwiseSpec {
            isa: isa_lane(Self::ISA_TAG),
            span: if packed {
                LiveSpan::Packed
            } else {
                LiveSpan::General
            },
            numel: input.numel(),
            worker_limit: cap_workers(query),
            flops_per_element: 1,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            // The register holds eight-byte elements: the wider side sets the lane count.
            dtype_bytes: 8,
            proposal: query.proposal(),
        })
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        let source = call.inputs()[0];
        let source_layout = source.spec().layout;
        let numel = source_layout.numel();

        if numel == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let destination = call.outputs()[0].as_mut_ptr();
        let source_base = source.as_ptr();

        if !source_layout.is_contiguous() {
            // SAFETY: every logical offset is a layout-proven initialized element start; the
            // destination is an exclusive packed buffer of `numel` elements.
            unsafe { convert_walk::<WIDEN>(source_base, destination, source_layout) };
            return Ok(KernelOutcome::Ready);
        }

        let configuration = call.configuration().unwrap_or(KernelConfiguration::OPAQUE);
        let workers = configuration.workers().max(1) as usize;
        let masked = configuration.tail() == TailStrategy::MaskedEdge;

        let ends = Ends {
            source: source_base.wrapping_add(source_layout.byte_offset()),
            destination,
        };

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }

            let (start, end) = partition_contiguous(numel, rank, workers);
            if start >= end {
                return;
            }

            // Capture the whole Sync pair (disjoint field capture would not be Sync).
            #[allow(clippy::redundant_locals)]
            let ends = ends;

            // SAFETY: ranks own disjoint `[start, end)` ranges of the initialized source and
            // the exclusive destination; the body's ISA was gated in `supports`.
            unsafe {
                convert_range(
                    (Self::BODY, Self::DIRECTION),
                    (
                        ends.source.add(start * Self::SOURCE_BYTES),
                        ends.destination.add(start * Self::DESTINATION_BYTES),
                    ),
                    (end - start, masked),
                );
            }
        })?;

        Ok(KernelOutcome::Ready)
    }
}

/// Source and destination bases for the ranked workers.
#[derive(Clone, Copy)]
struct Ends {
    source: *const u8,
    destination: *mut u8,
}

// SAFETY: workers join before the leases drop and write disjoint destination ranges.
unsafe impl Send for Ends {}
// SAFETY: workers only read the source and write disjoint destination ranges.
unsafe impl Sync for Ends {}

/// Serial logical-order conversion of a strided or offset source into packed storage.
///
/// # Safety
/// Every offset of `layout` addresses an initialized source element and `destination`
/// holds `layout.numel()` exclusive destination elements.
unsafe fn convert_walk<const WIDEN: bool>(
    source: *const u8,
    destination: *mut u8,
    layout: &crate::layout::Layout,
) {
    let mut index = 0usize;
    visit_logical_offsets(layout, |offset| {
        // SAFETY: `offset` starts an initialized element; `index` is a packed slot.
        unsafe {
            if WIDEN {
                let value = widen(source.add(offset).cast::<f32>().read_unaligned());
                destination.cast::<f64>().add(index).write_unaligned(value);
            } else {
                let value = narrow(source.add(offset).cast::<f64>().read_unaligned());
                destination.cast::<f32>().add(index).write_unaligned(value);
            }
        }
        index += 1;
    });
}
