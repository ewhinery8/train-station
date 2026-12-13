//! Packed groups of a primitive binary body share one finite-path branch and retain the canonical
//! NaN repair: eight vectors are computed, their NaN masks are OR-ed, and only a group with a NaN
//! lane takes the cold, outlined repair, which rereads the group's input operands. F32 and F64.

use crate::error::TensorError;
use crate::kernel::{KernelCall, Traversal, partition_contiguous};
use crate::ops::shared::bodies::RepairedBinaryBody;
use crate::ops::shared::drivers::run::mask_tail;
use crate::ops::shared::drivers::{packed_binary_tile, walk_tiles};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps, repair_nan};
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, F64x2, F64x4, F64x8, LaneMask};
use crate::ops::shared::simd::{Isa, PackedRange};

const GROUP: usize = 8;

/// Element types with packed grouped drivers.
pub(crate) trait PackedElement: LaneElement {
    /// # Safety
    /// `isa` is host available; `range` is a disjoint packed output partition of initialized
    /// inputs.
    unsafe fn drive<B: RepairedBinaryBody>(
        span: &PackedRange<Self>,
        range: (usize, usize),
        config: (Isa, B, bool),
    );
}

#[inline(always)]
pub(crate) fn run<B: RepairedBinaryBody, E: PackedElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<bool, TensorError> {
    let Some(isa) = isa else { return Ok(false) };
    let Some(configuration) = call.configuration() else {
        return Ok(false);
    };
    if configuration.traversal() != Traversal::PackedElementwise {
        return Ok(false);
    }

    let numel = call.outputs()[0].spec().layout.numel();
    // `Isa::width` counts F32 lanes; a group is eight vectors of this element type.
    if numel < GROUP * isa.width() * 4 / E::BYTES {
        return Ok(false);
    }

    let workers = configuration.workers().max(1) as usize;
    let mask = mask_tail(Some(isa), configuration.tail());
    launch::<B, E>(call, (body, isa), (numel, workers, mask))
}

fn launch<B: RepairedBinaryBody, E: PackedElement>(
    call: &mut KernelCall<'_>,
    kernel: (B, Isa),
    geometry: (usize, usize, bool),
) -> Result<bool, TensorError> {
    let (body, isa) = kernel;
    let (numel, workers, mask) = geometry;
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let span = PackedRange::<E>::from_inputs(
        [call.inputs()[0], call.inputs()[1]],
        &mut call.outputs()[0],
        (0, numel),
    );

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);
        // Capture the Sync range rather than its raw pointer fields.
        #[allow(clippy::redundant_locals)]
        let span = span;

        walk_tiles::<E>(start, end, |start, end| {
            // SAFETY: selected ISA is host gated; partitions are disjoint packed
            // initialized inputs/exclusive output, including byte-offset bases.
            unsafe { E::drive::<B>(&span, (start, end), (isa, body, mask)) };
        });
    })?;
    Ok(true)
}

trait PackedRepair: LaneOps {
    /// # Safety
    /// Host supports this ISA; all GROUP full vectors lie in initialized inputs.
    unsafe fn repair(span: &PackedRange<Self::Elem>, start: usize, values: &mut [Self; GROUP]);
}

/// # Safety
/// Selected lane ISA is enabled; range is a disjoint packed output partition.
#[inline(always)]
unsafe fn drive<L: PackedRepair, B: RepairedBinaryBody>(
    span: &PackedRange<L::Elem>,
    range: (usize, usize),
    body_mask: (B, bool),
) {
    let (body, mask) = body_mask;
    let (mut start, end) = range;
    let step = GROUP * L::WIDTH;
    let group_end = start + (end - start) / step * step;

    while start < group_end {
        // SAFETY: every group vector stays in the admitted full-vector prefix.
        let values: [L; GROUP] = core::array::from_fn(|lane| unsafe {
            let index = start + lane * L::WIDTH;
            B::raw(
                L::load(span.left.add(index)),
                L::load(span.right.add(index)),
            )
        });

        let mut nan = L::Mask::none();
        for value in &values {
            nan = nan.or(value.cmpne(*value));
        }

        let values = if nan.any() {
            // Keep exceptional stores/reloads off the finite branch. The cold
            // helper rereads input operands rather than retaining 16 vectors.
            let mut repaired = values;
            // SAFETY: same complete group and enabled lane ISA.
            unsafe { L::repair(span, start, &mut repaired) };
            repaired
        } else {
            values
        };

        for (lane, value) in values.into_iter().enumerate() {
            // SAFETY: each vector writes its exclusive logical group slots.
            unsafe { value.store(span.out.add(start + lane * L::WIDTH)) };
        }

        start += step;
    }

    // SAFETY: existing canonical vector/scalar or masked cleanup covers only
    // the remaining admitted slots, preserving configured tail strategy.
    unsafe { packed_binary_tile::<B, L>(body, span.left, span.right, span.out, start, end, mask) };
}

/// # Safety
/// Full input group is initialized and caller supports L's ISA.
#[inline(always)]
unsafe fn repair<L: LaneOps>(span: &PackedRange<L::Elem>, start: usize, values: &mut [L; GROUP]) {
    for (lane, value) in values.iter_mut().enumerate() {
        let nan = value.cmpne(*value);
        if nan.any() {
            let index = start + lane * L::WIDTH;
            // SAFETY: only full initialized vectors in this group are loaded.
            let inputs = unsafe {
                (
                    L::load(span.left.add(index)),
                    L::load(span.right.add(index)),
                )
            };
            *value = repair_nan(inputs, *value, nan);
        }
    }
}

macro_rules! packed {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled ISA.
        /// `range` is a disjoint packed output partition of initialized inputs in `span`.
        #[target_feature(enable = $feature)]
        unsafe fn $name<B: RepairedBinaryBody>(
            span: &PackedRange<<$lanes as LaneOps>::Elem>,
            range: (usize, usize),
            body_mask: (B, bool),
        ) {
            // SAFETY: same ISA and partition.
            unsafe { drive::<$lanes, B>(span, range, body_mask) };
        }

        impl PackedRepair for $lanes {
            /// # Safety
            /// Host supports this ISA; all GROUP full vectors lie in initialized inputs.
            #[cold]
            #[inline(never)]
            #[target_feature(enable = $feature)]
            unsafe fn repair(
                span: &PackedRange<Self::Elem>,
                start: usize,
                values: &mut [Self; GROUP],
            ) {
                // SAFETY: caller proves full input group and this lane ISA.
                unsafe { repair(span, start, values) };
            }
        }
    };
}

packed!(sse_f32, "sse2", F32x4);
packed!(avx2_f32, "avx2", F32x8);
packed!(avx512_f32, "avx512f", F32x16);
packed!(sse_f64, "sse2", F64x2);
packed!(avx2_f64, "avx2", F64x4);
packed!(avx512_f64, "avx512f", F64x8);

macro_rules! packed_element {
    ($elem:ty, $sse:ident, $avx2:ident, $avx512:ident) => {
        impl PackedElement for $elem {
            /// # Safety
            /// `isa` is host available; `range` is a disjoint packed output partition of
            /// initialized inputs.
            #[inline(always)]
            unsafe fn drive<B: RepairedBinaryBody>(
                span: &PackedRange<Self>,
                range: (usize, usize),
                config: (Isa, B, bool),
            ) {
                let (isa, body, mask) = config;
                // SAFETY: the caller proves the host ISA and the disjoint packed partition.
                unsafe {
                    match isa {
                        Isa::Sse => $sse(span, range, (body, mask)),
                        Isa::Avx2 => $avx2(span, range, (body, mask)),
                        Isa::Avx512 => $avx512(span, range, (body, mask)),
                    }
                }
            }
        }
    };
}

packed_element!(f32, sse_f32, avx2_f32, avx512_f32);
packed_element!(f64, sse_f64, avx2_f64, avx512_f64);
