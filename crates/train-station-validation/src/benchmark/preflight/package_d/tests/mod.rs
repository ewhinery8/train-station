use std::collections::BTreeSet;

use super::{MEMORY, expected_cells, lifecycle, summary};
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

#[test]
fn package_d_summary_rejects_the_stale_count_changed_memory_contract_and_incomplete_schema() {
    let text = format!(
        "format\tb3-package-d-export-v1\nfrozen_rows\t19\nselected_rows\t19\nrequests\t142\nmemory_lifecycle\t{MEMORY}\n"
    );
    assert_eq!(summary(&text).unwrap(), (19, 142));
    for invalid in [
        text.replace("frozen_rows\t19", "frozen_rows\t16"),
        text.replace("requests\t142", "requests\t141"),
        text.replace("calls128", "calls1"),
        text.replace("selected_rows\t19\n", ""),
    ] {
        assert!(summary(&invalid).is_err());
    }
}

#[test]
fn package_d_cells_distinguish_all_scopes_resets_workers_and_memory_receipts() {
    let mut names = BTreeSet::from(["mlp_gelu".into(), "mlp_accumulate_unequal".into()]);
    names.extend((0..17).map(|ordinal| format!("cnn_fixture{ordinal}")));
    let expected = expected_cells(&names);
    assert_eq!(expected.len(), 142);
    assert_eq!(
        expected
            .iter()
            .filter(|cell| cell.lifecycle == "memory-v1")
            .count(),
        42
    );
    assert!(expected.iter().all(|cell| cell.scope == "update"
        || (cell.row.starts_with("mlp_")
            && cell.reset == "clear"
            && cell.lifecycle != "memory-v1")));
    let mut missing = expected.clone();
    missing.pop_first();
    assert_ne!(missing, expected);
}

#[test]
fn package_d_lifecycle_rejects_a_single_call_or_changed_cold_memory_boundary() {
    let fields = [
        "workload-package-D",
        "mlp_gelu",
        "Mlp",
        "101",
        "1",
        "update",
        "clear",
        "memory-v1",
        "request.bin",
        "hash",
        "reference.bin",
        "hash",
        "shadow.bin",
        "hash",
    ];
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 128, 1)
        .with_tracking(0)
        .with_warmup(8);
    let request = CaseRequest::new(
        "workload-package-D-mlp_gelu-update-clear-memory-v1-seed101-w1",
        ("graph_probe", "1.0.0"),
        (vec![], vec![]),
    )
    .with_timing(ticket);
    assert_eq!(lifecycle(&request, &fields).unwrap(), ticket);
    for changed in [
        TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
            .with_tracking(0)
            .with_warmup(8),
        TimingTicket::new(TimingScope::ForwardCold, 128, 1)
            .with_tracking(0)
            .with_warmup(8),
        ticket.with_tracking(1),
        ticket.with_warmup(0),
    ] {
        assert!(lifecycle(&request.clone().with_timing(changed), &fields).is_err());
    }
}
