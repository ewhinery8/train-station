//! Packed half Div schedules, selected only by an explicit configuration. Automatic selection
//! keeps the scalar schedule, including the existing half adapters' F32 conversions.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationMode, ConfigurationQuery, ConfigurationSet, ElementwiseSpec, KernelCall,
    KernelOutcome, LiveSpan, TailStrategy, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::ops::div::kernels::cpu::DivBody;
use crate::ops::shared::cpu::{elementwise_configs, packed_widths};
use crate::ops::shared::drivers::run::{isa_lane, mask_tail};
use crate::ops::shared::drivers::{packed_binary_tile, ranked_layout, walk_tiles};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::simd::{Isa, PackedRange};

pub(in crate::ops::div) fn configurations(
    query: ConfigurationQuery<'_>,
    isa: Option<Isa>,
) -> ConfigurationSet {
    let lane = isa_lane(isa);
    let mut result = elementwise_configs(query, lane);
    let signature = query.signature();
    let ([left, right], [output]) = (signature.inputs, signature.outputs) else {
        return result;
    };

    let is_half = left.dtype == F16_DTYPE.identity() || left.dtype == BF16_DTYPE.identity();

    if !is_half
        || left.dtype != right.dtype
        || left.dtype != output.dtype
        || output.layout.numel() == 0
        || output.layout.rank() == 0
        || !packed_widths([left.layout, right.layout, output.layout], [2, 2])
        || query.mode() != ConfigurationMode::Seed
    {
        return result;
    }

    let numel = output.layout.numel();
    let (logical_bytes, cache_bytes, issued_bytes) = signature_access(signature);
    let candidates = elementwise_candidates(ElementwiseSpec {
        isa: lane,
        span: LiveSpan::Packed,
        numel,
        worker_limit: cap_workers(query),
        flops_per_element: 1,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        // Half adapters use F32 registers: 4/8/16 results, not 8/16/32 half lanes.
        dtype_bytes: 4,
        proposal: query.proposal(),
    });

    for &configuration in candidates.as_slice() {
        let name = match (configuration.workers(), configuration.tail()) {
            (1, TailStrategy::MaskedEdge) => "half-packed-serial-masked-edge",
            (1, _) => "half-packed-serial-scalar-cleanup",
            (2, _) => "half-packed-team2-scalar-cleanup",
            (4, _) => "half-packed-team4-scalar-cleanup",
            _ => unreachable!("seed elementwise teams are one, two or four"),
        };
        result.push(configuration.force_alias(name));
    }

    result
}

#[inline]
pub(in crate::ops::div) fn is_selected(call: &KernelCall<'_>) -> bool {
    call.configuration()
        .is_some_and(|configuration| configuration.identity().name().starts_with("half-packed-"))
}

pub(in crate::ops::div) fn run(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        launch::<F16>(isa, call)
    } else {
        launch::<Bf16>(isa, call)
    }
}

fn launch<E: LaneElement>(
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let configuration = call.configuration().expect("bound packed half schedule");
    let numel = call.outputs()[0].spec().layout.numel();
    let workers = configuration.workers() as usize;
    let mask = mask_tail(isa, configuration.tail());

    let span = PackedRange::<E>::from_inputs(
        [call.inputs()[0], call.inputs()[1]],
        &mut call.outputs()[0],
        (0, numel),
    );

    call.run_ranked(
        workers,
        ranked_layout(|rank| {
            if rank >= workers {
                return;
            }
            let (start, end) = partition_contiguous(numel, rank, workers);
            // Capture the complete Sync range, rather than its raw pointer fields.
            #[allow(clippy::redundant_locals)]
            let span = span;

            walk_tiles::<E>(start, end, |start, end| {
                // SAFETY: configuration admission proves same-width packed spans and host ISA;
                // joined workers write disjoint output partitions. Offsets are in the bases.
                unsafe { drive(&span, (start, end), (isa, mask)) };
            });
        }),
    )?;
    Ok(KernelOutcome::Ready)
}

/// # Safety
/// The host supports `isa`; `range` covers initialized packed inputs and exclusive output.
unsafe fn drive<E: LaneElement>(
    span: &PackedRange<E>,
    range: (usize, usize),
    dispatch: (Option<Isa>, bool),
) {
    let (start, end) = range;
    let (isa, mask) = dispatch;

    // SAFETY: the selected host ISA and disjoint initialized/exclusive spans apply to each arm.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Sse) => sse(span, range, mask),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2) => avx2(span, range, mask),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx512) => avx512(span, range, mask),
            _ => packed_binary_tile::<DivBody, E::Scalar>(
                DivBody, span.left, span.right, span.out, start, end, mask,
            ),
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! packed_tier {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// Host supports this tier; the range is an initialized/exclusive packed partition.
        #[target_feature(enable = $feature)]
        unsafe fn $name<E: LaneElement>(span: &PackedRange<E>, range: (usize, usize), mask: bool) {
            // SAFETY: this function enables the tier over the caller-proved partition.
            unsafe {
                packed_binary_tile::<DivBody, E::$lanes>(
                    DivBody, span.left, span.right, span.out, range.0, range.1, mask,
                );
            }
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
packed_tier!(sse, "sse2", Sse);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
packed_tier!(avx2, "avx2,fma", Avx2);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
packed_tier!(avx512, "avx512f", Avx512);
