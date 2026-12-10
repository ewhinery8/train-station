//! Frozen I32 timing panel for the integer capabilities, through the existing worker protocol.
use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};
const ALL: [u8; 5] = [0; 5];
const CAST: [u8; 8] = [3, 0, 0, 0, 0, 0, 0, 0];
pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    if !scopes.contains(&TimingScope::ForwardWarm) {
        return Vec::new();
    }
    let mut items = Vec::new();
    for (operation, binary, attributes) in [
        ("add_int", true, &[][..]),
        ("sub_int", true, &[][..]),
        ("mul_int", true, &[][..]),
        ("div_int", true, &[][..]),
        ("div_trunc_int", true, &[][..]),
        ("fmod_int", true, &[][..]),
        ("eq_int", true, &[][..]),
        ("lt_int", true, &[][..]),
        ("ne_int", true, &[][..]),
        ("le_int", true, &[][..]),
        ("gt_int", true, &[][..]),
        ("ge_int", true, &[][..]),
        ("bitwise_and_int", true, &[][..]),
        ("bitwise_or_int", true, &[][..]),
        ("bitwise_xor_int", true, &[][..]),
        ("bitwise_not_int", false, &[][..]),
        ("shift_left_int", true, &[][..]),
        ("shift_right_int", true, &[][..]),
        ("sum_int", false, &[][..]),
        ("sum_dims_int", false, &ALL[..]),
        ("product_int", false, &ALL[..]),
        ("mean_int", false, &ALL[..]),
        ("isfinite_int", false, &[][..]),
        ("isnan_int", false, &[][..]),
        ("isinf_int", false, &[][..]),
        ("cast_int", false, &CAST[..]),
    ] {
        let contract = if operation == "cast_int" {
            "cast"
        } else {
            operation
        };
        for (class, count) in [("tiny", 8u32), ("tail", 33), ("large", 1_000_003)] {
            for workers in [1, 0] {
                let suffix = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    workers,
                    dims_a: [count, 1, 1],
                    rank_b: u8::from(binary),
                    dims_b: [count, 1, 1],
                    tracking: 0,
                    flops_per_element: Some(u32::from(matches!(operation, "div_int" | "mean_int"))),
                    attributes,
                    ..WorkItem::base(format!("{operation}-{class}-{suffix}"), contract, class)
                });
            }
        }
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [64, 64, 1],
            rank_b: if binary { 2 } else { 0 },
            dims_b: [64, 64, 1],
            tracking: 0,
            flops_per_element: Some(u32::from(matches!(operation, "div_int" | "mean_int"))),
            attributes,
            pattern: TimingPattern::Transposed,
            ..WorkItem::base(
                format!("{operation}-transposed64-serial"),
                contract,
                "irregular",
            )
        });
    }
    items
}

#[cfg(all(test, feature = "libtorch-reference"))]
#[test]
fn every_matched_integer_timing_family_runs_its_native_recipe() {
    use crate::worker::{CaseRequest, TimingTicket, WorkerOutcome, probe_native_timed};
    for item in grid(&[TimingScope::ForwardWarm]) {
        if item.operation == "mean_int" || !item.case_id.ends_with("-tiny-serial") {
            continue;
        }
        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
            .with_tracking(0)
            .with_pattern(item.pattern)
            .with_shape((item.rank_a, item.dims_a), (item.rank_b, item.dims_b));
        let request = CaseRequest::new(
            item.case_id.clone(),
            (item.operation, "1.0.0"),
            (item.attributes.to_vec(), Vec::new()),
        )
        .with_timing(ticket);
        let outcome = probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert!(facts.fence_observed() && facts.output_bytes() > 0);
    }
}
