//! Tests that timing reports match the configured budget and the selected worker admission.

use super::super::{observe, shape_roofline};
use crate::benchmark::eligibility::{Gate, configured_budget_match, judge};
use crate::worker::{PathId, TimedFacts, WorkerOutcome};

fn outcome(budget: u32, admissions: &[u32]) -> WorkerOutcome {
    WorkerOutcome::Timed {
        facts: TimedFacts::new(20_000_000, (10_000, 1_000_000, 1_000_000, 1_000_000))
            .with_output(1_000_000, 1)
            .with_grant(budget, admissions.iter().copied().max().unwrap_or(0))
            .with_isa(1)
            .with_flags(4),
        paths: admissions
            .iter()
            .map(|&workers| PathId::with_schedule(("add_cpu_scalar", "1.0.0"), ("test", workers)))
            .collect(),
        owner_walls: Vec::new(),
    }
}

#[test]
fn equal_budgets_allow_different_or_unobserved_native_teams() {
    for admission in [0, 1, 2, 4, 24] {
        let native = TimedFacts::new(20_000_000, (0, 0, 0, 0)).with_grant(24, admission);
        assert!(
            judge(Gate {
                budget_match: configured_budget_match(24, Some(native)),
                ..Gate::clear()
            })
            .speed_eligible
        );

        let unmatched = judge(Gate {
            budget_match: configured_budget_match(8, Some(native)),
            ..Gate::clear()
        });
        assert!(!unmatched.speed_eligible);
        assert!(unmatched.oracle_eligible);
        assert_eq!(
            unmatched.speed_reason,
            "reference configured worker budget differs from candidate budget"
        );
    }
}

#[test]
fn selected_admission_survives_larger_budget_and_matches_only_its_ceiling() {
    let probe = crate::benchmark::timing::tests::probe(0.0);
    let serial = observe(&outcome(24, &[1]));

    assert_eq!(
        (
            serial.worker_budget,
            serial.admitted,
            serial.uniform_workers
        ),
        (24, 1, Some(1))
    );

    let roof = shape_roofline(&probe, &serial, (1_000, true));
    assert!(roof.bandwidth_known && roof.peak_known && roof.calibration_failed);

    for admissions in [&[2][..], &[4][..], &[1, 2][..], &[][..]] {
        let observed = observe(&outcome(24, admissions));
        let roof = shape_roofline(&probe, &observed, (1_000, true));
        assert!(!roof.bandwidth_known && !roof.peak_known && !roof.calibration_failed);
        assert_eq!(roof.attainable, 0.0);
    }

    let unknown = observe(&outcome(24, &[]));
    assert_eq!(unknown.admitted, 0);
    assert_eq!(unknown.uniform_workers, None);
}

#[test]
fn serial_selected_under_pooled_cap_preserves_dispatch_and_block_gates() {
    let mut observed = observe(&outcome(24, &[1]));
    observed.issued_bytes = 4;
    observed.flops = 0;

    let roof = shape_roofline(
        &crate::benchmark::timing::tests::probe(0.0),
        &observed,
        (40, true),
    );
    assert_eq!(roof.fraction, 1.25);
    assert!(roof.calibration_failed);

    let slow = shape_roofline(
        &crate::benchmark::timing::tests::probe(0.0),
        &observed,
        (19_999_999, true),
    );
    assert_eq!(
        crate::benchmark::timing_status::status_of(&observed, (&slow, 19_999_999), 20_000_000).0,
        "inconclusive"
    );
    assert_eq!(
        crate::benchmark::timing_status::status_of(&observed, (&roof, 20_000_000), 20_000_000).0,
        "fail"
    );
}

#[test]
fn serial_guarded_traffic_uses_selected_workers_instead_of_budget() {
    let (item, outcome, mut observed) =
        crate::benchmark::timing::tests::traffic_case((16, 1), ("serial-scalar-cleanup", "1.0.0"));
    observed.worker_budget = 24;
    assert!(crate::benchmark::timing_traffic::adjust(&item, &outcome, &mut observed).is_some());
    assert_eq!(observed.issued_bytes, 16 * 8);
}
