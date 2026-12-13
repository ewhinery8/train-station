//! Frozen manifest, existing control identity and offset/transpose storage checks.

use std::collections::BTreeSet;

use super::grid;
use crate::worker::TimingScope;

#[test]
fn div_floor_integer_manifest_is_finite_unique_forward_only_and_opt_in() {
    let rows = crate::benchmark::div_floor_integer_literal_requests(3, 1);
    assert_eq!(rows.len(), 352);
    let names: BTreeSet<_> = rows.iter().map(|row| row.case_id()).collect();
    assert_eq!(names.len(), rows.len());
    assert_eq!(
        rows.iter()
            .filter(|row| row.case_id().contains("offset33"))
            .count(),
        12
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row.case_id().contains("transpose3x11"))
            .count(),
        12
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row.case_id().contains("left0"))
            .count(),
        24
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row.case_id().contains("right0"))
            .count(),
        24
    );
    for row in &rows {
        let ticket = row.timing().unwrap();
        assert_eq!(row.operation_name(), "div_floor");
        assert_eq!(ticket.scope(), TimingScope::ForwardWarm);
        assert_eq!(
            (ticket.iterations(), ticket.warmup(), ticket.tracking()),
            (3, 1, 0)
        );
        assert!([1, 4].contains(&ticket.workers()));
    }
    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::ForwardCold,
        TimingScope::ProcessCold,
        TimingScope::RetainedBackward,
    ] {
        assert!(grid(&[scope]).is_empty());
    }
    assert!(grid(&[]).is_empty());
    let schedule = crate::benchmark::scopes::schedule(
        &train_station::runtime::HardwareProfile::detect(),
        &[TimingScope::ForwardWarm],
    );
    assert!(
        schedule
            .iter()
            .all(|row| !names.contains(row.case_id.as_str()))
    );
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|row| !names.contains(row.case_id()))
    );
}

#[test]
fn div_floor_integer_twins_preserve_all_integer_remainder_fixture_and_ticket_bytes() {
    let rows = crate::benchmark::div_floor_integer_literal_requests(3, 1);
    let controls = crate::benchmark::remainder_integer_literal_requests(3, 1);
    assert_eq!(controls.len(), 160);
    for (row, control) in rows.iter().zip(controls) {
        assert_eq!(row.fixture(), control.fixture());
        assert_eq!(row.timing(), control.timing());
        assert_eq!(
            row.case_id(),
            control.case_id().replacen("remainder-", "div_floor-", 1)
        );
    }
}

/// Freeze the complete request wire, including IDs, dtype/storage operand bits and tickets.
#[test]
fn div_floor_integer_complete_wire_manifest_is_frozen() {
    let mut hash = 0xcbf29ce484222325u64;
    for request in crate::benchmark::div_floor_integer_literal_requests(3, 1) {
        for byte in request
            .encode(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap()
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    assert_eq!(
        hash, 0xdd45_ebcd_e6cb_07ab,
        "complete request FNV-1a64: {hash:016x}"
    );
}

#[test]
#[allow(clippy::print_stdout)]
fn mixed_div_floor_complete_backward_wire_manifest_is_frozen() {
    let rows = crate::benchmark::mixed_div_floor_backward_requests(3, 1);
    assert_eq!(rows.len(), 56);
    let mut hash = 0xcbf29ce484222325u64;
    for request in rows {
        for byte in request
            .encode(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap()
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    assert_eq!(
        hash, 0x45f3_739d_18c7_5b8d,
        "backward request FNV-1a64: {hash:016x}"
    );
}
