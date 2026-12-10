//! Shared packed-team and serial-layout driver of the two floor operations.

use super::walk::{apply_span, apply_walk};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelConfiguration, KernelOutcome,
    partition_contiguous,
};
use crate::ops::div_floor::element::FloorElement;
use crate::ops::shared::cpu::{direct_serial, elementwise_configs, packed_elementwise};
use crate::ops::shared::simd::{Isa, PackedRange};

/// The configurations of a packed or direct call: the scalar lane, with a team when packed.
/// The vector entries declare the same scalar lane and a scalar cleanup, since the element rule
/// is scalar.
pub(in crate::ops) fn configurations(
    query: ConfigurationQuery<'_>,
    cleanup_only: bool,
) -> ConfigurationSet {
    let signature = query.signature();
    if !packed_elementwise(
        signature.inputs[0].layout,
        signature.inputs[1].layout,
        signature.outputs[0].layout,
    ) {
        return direct_serial(query, IsaLane::Scalar);
    }

    let configurations = elementwise_configs(query, IsaLane::Scalar);
    if cleanup_only {
        configurations.scalar_cleanup_only()
    } else {
        configurations
    }
}

/// Runs `rule` over the call, under `isa`'s target features when it names one.
pub(in crate::ops) fn run_rule<E, R>(
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
    rule: R,
) -> Result<KernelOutcome, TensorError>
where
    E: FloorElement,
    R: Fn(E, E) -> E + Copy + Send + Sync,
{
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let packed = packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );
    let numel = call.outputs()[0].spec().layout.numel();

    if !packed || numel == 0 {
        apply_walk::<E>([left, right], &mut call.outputs()[0], rule);
        return Ok(KernelOutcome::Ready);
    }

    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let span = PackedRange::<E>::from_inputs([left, right], &mut call.outputs()[0], (0, numel));
    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }
        let part = partition_contiguous(numel, rank, workers);
        let mut span = span;
        span.start = part.0;
        span.end = part.1;
        // SAFETY: the partition is a disjoint packed span of initialized inputs and exclusive
        // output slots, and `supports` proved the host ISA of an entry that names one.
        unsafe { apply_lane(span, isa, rule) };
    })?;

    Ok(KernelOutcome::Ready)
}

/// # Safety
/// `span` covers initialized inputs and exclusive output slots; when `isa` is `Some`, the host
/// supports it.
unsafe fn apply_lane<E, R>(span: PackedRange<E>, isa: Option<Isa>, rule: R)
where
    E: FloorElement,
    R: Fn(E, E) -> E + Copy,
{
    match isa {
        // SAFETY: the caller's span contract.
        None => unsafe { apply_span(span, rule) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved the host ISA and the span contract.
        Some(Isa::Sse) => unsafe { x86::sse(span, rule) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved the host ISA and the span contract.
        Some(Isa::Avx2) => unsafe { x86::avx2(span, rule) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the caller proved the host ISA and the span contract.
        Some(Isa::Avx512) => unsafe { x86::avx512(span, rule) },
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        Some(_) => unreachable!("x86 specialists are ineligible on this target"),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use crate::ops::div_floor::element::FloorElement;
    use crate::ops::div_floor::forward::walk::apply_span;
    use crate::ops::shared::simd::PackedRange;

    /// # Safety
    /// The host supports SSE2; `span` covers initialized inputs and exclusive output slots.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse<E: FloorElement>(span: PackedRange<E>, rule: impl Fn(E, E) -> E) {
        // SAFETY: the caller's span contract.
        unsafe { apply_span(span, rule) }
    }

    /// # Safety
    /// The host supports AVX2; `span` covers initialized inputs and exclusive output slots.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2<E: FloorElement>(span: PackedRange<E>, rule: impl Fn(E, E) -> E) {
        // SAFETY: the caller's span contract.
        unsafe { apply_span(span, rule) }
    }

    /// # Safety
    /// The host supports AVX-512F; `span` covers initialized inputs and exclusive output slots.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512<E: FloorElement>(span: PackedRange<E>, rule: impl Fn(E, E) -> E) {
        // SAFETY: the caller's span contract.
        unsafe { apply_span(span, rule) }
    }
}
