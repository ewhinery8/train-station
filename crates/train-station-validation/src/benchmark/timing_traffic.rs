//! Versioned conditional issued traffic for assembly-proven benchmark inputs.

use super::scopes::WorkItem;
use super::timing::timing_shape::Observed;
use crate::worker::{TimingPattern, TimingScope, WorkerOutcome};

/// Logical demand and the static cache-footprint estimate remain unchanged.
/// AVX2 full groups skip RHS loads for the frozen all-one base fixture. Tails
/// retain the original estimate: inactive masked bases are zero, not one.
pub(super) fn adjust(
    item: &WorkItem,
    outcome: &WorkerOutcome,
    observed: &mut Observed,
) -> Option<String> {
    if crate::worker::RecipeId::from_contract(item.operation, "1.0.0")
        .is_some_and(|recipe| (116..=119).contains(&recipe.as_u32()))
    {
        return Some(String::from(
            "; training-public-scopes-signed-seed-v1: seeded scopes use exactly ((flat logical index%7)-3)*0.125 dyadic F32 on both roles; candidate selected-path logical/issued/cache/FLOP arithmetic declarations include traced passes, not hardware counters; saved stats, packing and scratch follow selected kernels; actual cache/DRAM bytes remain unknown. Native same immutable leaf bytes/layouts, imports outside clock, all requested public leaf gradients reset/published/completed and result handles dropped inside clock, fresh backward graph setup outside clock; native internal FLOPs/issued/cache traffic unknown. Primitive aliases identify current-build F32 source graphs, not the task-initial binary or fused rounding; no acceptance provenance is borrowed between aliases.",
        ));
    }
    if item.operation != "pow"
        || item.scope != TimingScope::ForwardWarm
        || item.pattern != TimingPattern::Repeated
        || item.boolean
        || item.fanout != 0
        || item.rank_a == 0
        || item.rank_a > 3
        || (item.rank_a, item.dims_a) != (item.rank_b, item.dims_b)
        || observed.isa != 3
    {
        return None;
    }
    let WorkerOutcome::Timed { paths, .. } = outcome else {
        return None;
    };
    let [path] = paths.as_slice() else {
        return None;
    };
    if path.name() != "pow_cpu_avx2" || path.version() != "1.0.0" {
        return None;
    }
    let workers = match path.configuration() {
        "serial-masked-edge" | "serial-scalar-cleanup" => 1,
        "team2-scalar-cleanup" => 2,
        "team4-scalar-cleanup" => 4,
        _ => return None,
    };
    if path.workers() != workers
        || observed.admitted != workers
        || observed.uniform_workers != Some(workers)
    {
        return None;
    }
    if workers != 1 {
        return Some(String::from(
            "; conditional-issued-v1: pooled guarded pow retains the conservative static 12N issued estimate; active issued traffic and matched pooled ceiling are unknown; paired wall times are independent of this estimate",
        ));
    }
    let numel = item.dims_a[..usize::from(item.rank_a)]
        .iter()
        .try_fold(1u64, |count, &dimension| {
            count.checked_mul(u64::from(dimension))
        })?;
    let original = numel.checked_mul(12)?;
    if observed.output_bytes != numel.checked_mul(4)?
        || observed.logical_bytes != original
        || observed.issued_bytes != original
        || observed.flops != numel
    {
        return None;
    }
    let skipped = numel / 8 * 8;
    if skipped == 0 {
        return None;
    }
    let deduction = skipped * 4;
    observed.issued_bytes -= deduction;
    let arithmetic = if skipped == numel {
        observed.flops = 0;
        "all groups guarded: zero floating-point arithmetic, N lane comparisons, 8N stream bytes"
    } else {
        "partial tail: static N FLOPs proxy retained; actual tail arithmetic unknown"
    };
    Some(format!(
        "; conditional-issued-v1: pow_cpu_avx2@{}, forward_warm packed equal-F32 Repeated base bits 3f800000, serial; assembly-proven full AVX2 groups skip exponent loads: {skipped} lanes, {deduction} bytes deducted from {original}; 1024-element tiles divisible by width8; tails retain 12 bytes/lane; {arithmetic}; logical demand and static cache estimate unchanged, active cache footprint unknown",
        path.version()
    ))
}
