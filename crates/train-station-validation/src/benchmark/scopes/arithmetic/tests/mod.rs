//! The frozen same-dtype `add`/`sub`/`mul`/true-`div` literal rows.
//!
//! Changed-clock lineage: these case ids are new. Generated family rows keep their ids, empty
//! fixtures and tracking (3 on the float families, 0 on `_int`). No existing paired id is
//! redefined, so a later acceptance pairs these rows only against a worker that contains them.

use std::collections::{BTreeMap, BTreeSet};

use super::grid;
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal};
use crate::worker::{TimingPattern, TimingScope, WorkerOutcome};

const OPERATIONS: [&str; 4] = ["add", "sub", "mul", "div"];
const DTYPES: [&str; 5] = ["f32", "f64", "i32", "f16", "bf16"];
const GRANTS: [&str; 2] = ["serial", "workers4"];

struct Spec {
    class: &'static str,
    layout: &'static str,
    backward: bool,
}

const SPECS: [Spec; 8] = [
    Spec {
        class: "a",
        layout: "n9",
        backward: true,
    },
    Spec {
        class: "b",
        layout: "n9",
        backward: true,
    },
    Spec {
        class: "a",
        layout: "n65537",
        backward: true,
    },
    Spec {
        class: "b",
        layout: "n65537",
        backward: true,
    },
    Spec {
        class: "a",
        layout: "bcast-row",
        backward: true,
    },
    Spec {
        class: "a",
        layout: "bcast-column",
        backward: true,
    },
    Spec {
        class: "a",
        layout: "transposed64",
        backward: false,
    },
    Spec {
        class: "b",
        layout: "transposed64",
        backward: false,
    },
];

fn frozen_ids(clock: &str) -> BTreeSet<String> {
    let backward = clock == "fb";
    let mut ids = BTreeSet::new();
    for operation in OPERATIONS {
        for dtype in DTYPES {
            if backward && dtype == "i32" {
                continue;
            }
            for spec in SPECS {
                if backward && !spec.backward {
                    continue;
                }
                for grant in GRANTS {
                    ids.insert(format!(
                        "{operation}-{dtype}-{}-{}-varied-{clock}-{grant}",
                        spec.class, spec.layout
                    ));
                }
            }
        }
    }
    ids
}

fn rows(scope: TimingScope) -> Vec<WorkItem> {
    grid(&[scope])
}

fn forward_rows() -> Vec<WorkItem> {
    rows(TimingScope::ForwardWarm)
}

fn backward_rows() -> Vec<WorkItem> {
    rows(TimingScope::ForwardBackward)
}

fn all_rows() -> Vec<WorkItem> {
    let mut items = forward_rows();
    items.extend(backward_rows());
    items
}

#[test]
fn arithmetic_literal_grid_matches_the_frozen_dtype_class_layout_and_scope_rows() {
    for (scope, clock, count, tracking) in [
        (TimingScope::ForwardWarm, "fw", 4 * 5 * 8 * 2, 0u8),
        (TimingScope::ForwardBackward, "fb", 4 * 4 * 6 * 2, 3u8),
    ] {
        let items = rows(scope);
        let ids: BTreeSet<String> = items.iter().map(|item| item.case_id.clone()).collect();
        assert_eq!(items.len(), count, "{clock}");
        assert_eq!(ids, frozen_ids(clock), "{clock}");
        let mut per_dtype = BTreeMap::<String, usize>::new();
        let mut per_class = BTreeMap::<String, usize>::new();
        let mut per_layout = BTreeMap::<String, usize>::new();
        for item in &items {
            assert_eq!(item.scope, scope);
            assert_eq!(item.tracking, tracking, "{}", item.case_id);
            assert_eq!(item.pattern, TimingPattern::Repeated, "{}", item.case_id);
            assert_eq!(item.class_name, "arithmetic-literal");
            assert_eq!(item.fanout, 0);
            assert!(item.workers == 1 || item.workers == 4, "{}", item.case_id);
            assert!(item.literal.is_some(), "{}", item.case_id);
            let mut parts = item.case_id.split('-');
            let _operation = parts.next().unwrap();
            let dtype = parts.next().unwrap().to_string();
            let class = parts.next().unwrap().to_string();
            let layout = if item.case_id.contains("bcast-row") {
                "bcast-row"
            } else if item.case_id.contains("bcast-column") {
                "bcast-column"
            } else if item.case_id.contains("transposed64") {
                "transposed64"
            } else if item.case_id.contains("-n65537-") {
                "n65537"
            } else {
                "n9"
            };
            *per_dtype.entry(dtype).or_default() += 1;
            *per_class.entry(class).or_default() += 1;
            *per_layout.entry(layout.to_string()).or_default() += 1;
        }
        for dtype in DTYPES {
            let expected = if clock == "fb" && dtype == "i32" {
                0
            } else if clock == "fb" {
                4 * 6 * 2
            } else {
                4 * 8 * 2
            };
            assert_eq!(
                per_dtype.get(dtype).copied().unwrap_or(0),
                expected,
                "{dtype} {clock}"
            );
        }
        assert!(per_class["a"] > 0 && per_class["b"] > 0, "{clock}");
        for layout in ["n9", "n65537", "bcast-row", "bcast-column", "transposed64"] {
            let seen = per_layout.get(layout).copied().unwrap_or(0);
            if clock == "fb" && layout == "transposed64" {
                assert_eq!(seen, 0, "{layout}");
            } else {
                assert!(seen > 0, "{layout} {clock}");
            }
        }
    }
}

#[test]
fn arithmetic_literal_only_forward_and_finite_backward_request_rows() {
    for scope in [
        TimingScope::ForwardCold,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ProcessCold,
    ] {
        assert!(grid(&[scope]).is_empty(), "{scope:?}");
    }
    assert_eq!(
        grid(&[TimingScope::ForwardBackward, TimingScope::ForwardWarm]).len(),
        forward_rows().len() + backward_rows().len()
    );
    assert!(
        backward_rows().iter().all(|item| {
            !item.case_id.contains("transposed") && !item.case_id.contains("-i32-")
        })
    );
}

fn output_elements(item: &WorkItem) -> u64 {
    let left = &item.dims_a[..usize::from(item.rank_a)];
    let right = &item.dims_b[..usize::from(item.rank_b)];
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|axis| {
            let pick = |dims: &[u32]| {
                (axis + dims.len())
                    .checked_sub(rank)
                    .map_or(1, |index| dims[index])
            };
            u64::from(pick(left).max(pick(right)))
        })
        .product()
}

fn operand_elements(rank: u8, dims: [u32; 3]) -> u64 {
    dims[..usize::from(rank)]
        .iter()
        .map(|&count| u64::from(count))
        .product()
}

fn width_of(dtype: &str) -> u64 {
    match dtype {
        "f64" => 8,
        "f16" | "bf16" => 2,
        _ => 4,
    }
}

fn dtype_of(item: &WorkItem) -> &str {
    item.case_id.split('-').nth(1).unwrap()
}

#[test]
fn arithmetic_literal_rows_encode_one_dtype_on_the_literal_wire() {
    let mut strided = 0;
    for item in &all_rows() {
        let dtype = dtype_of(item);
        let encoded = Literal::of(item).unwrap().encode(item).unwrap();
        assert!(encoded.len() < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame());
        let request = crate::benchmark::timing::request(item, (1, 0, 0));
        assert_eq!(request.fixture(), encoded, "{}", item.case_id);
        assert_eq!(request.timing().unwrap().tracking(), item.tracking);
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
        assert!(
            fixture.bases().iter().all(|base| base.dtype() == dtype),
            "{}",
            item.case_id
        );
        let is_strided = item.case_id.contains("transposed64");
        assert_eq!(
            item.shape_class() == "strided",
            is_strided,
            "{}",
            item.case_id
        );
        let class = if DivisorClass::of(item) == DivisorClass::Single {
            "b"
        } else {
            "a"
        };
        assert!(
            item.case_id.contains(&format!("-{class}-")),
            "{}",
            item.case_id
        );
        strided += usize::from(is_strided);
    }
    assert_eq!(strided, 4 * 5 * 2 * 2);
}

fn declared_bytes(item: &WorkItem) -> u64 {
    let width = width_of(dtype_of(item));
    let output = output_elements(item);
    if item.scope == TimingScope::ForwardBackward {
        width
            * (output
                + operand_elements(item.rank_a, item.dims_a)
                + operand_elements(item.rank_b, item.dims_b))
    } else {
        width * output
    }
}

fn assert_clock(item: &WorkItem, outcome: WorkerOutcome) {
    let WorkerOutcome::Timed { facts, .. } = outcome else {
        panic!("{} returned no timing facts", item.case_id);
    };
    assert!(
        facts.fence_observed() && !facts.work_skipped(),
        "{}",
        item.case_id
    );
    assert_eq!(
        facts.output_bytes(),
        declared_bytes(item),
        "{}",
        item.case_id
    );
}

#[test]
fn arithmetic_literal_candidate_clock_matches_declared_bytes() {
    let registry = crate::worker::CandidateRegistry::seed().unwrap();
    for item in all_rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_candidate_timed(&registry, &request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        assert_clock(&item, outcome);
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn arithmetic_literal_native_clock_matches_declared_bytes() {
    for item in all_rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        assert_clock(&item, outcome);
    }
}

#[test]
fn arithmetic_literal_schedule_keeps_generated_family_rows() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items = crate::benchmark::scopes::schedule(
        &hardware,
        &[TimingScope::ForwardWarm, TimingScope::ForwardBackward],
    );
    let added: BTreeSet<_> = all_rows().into_iter().map(|item| item.case_id).collect();
    let scheduled: BTreeSet<_> = items
        .iter()
        .filter(|item| item.class_name == "arithmetic-literal")
        .map(|item| item.case_id.clone())
        .collect();
    assert_eq!(scheduled, added);
    assert_eq!(
        items
            .iter()
            .filter(|item| added.contains(&item.case_id))
            .count(),
        added.len()
    );

    let generated = [
        "add", "sub", "mul", "div", "add_f64", "sub_f64", "mul_f64", "div_f64", "add_int",
        "sub_int", "mul_int", "div_int",
    ];
    let mut counts = [0u32; 12];
    for item in items.iter().filter(|item| item.literal.is_none()) {
        let Some(index) = generated.iter().position(|name| *name == item.operation) else {
            continue;
        };
        assert!(
            crate::benchmark::timing::request(item, (1, 0, 0))
                .fixture()
                .is_empty(),
            "{}",
            item.case_id
        );
        assert!(!added.contains(&item.case_id), "{}", item.case_id);
        counts[index] += 1;
    }
    assert!(counts.iter().all(|count| *count > 0), "{counts:?}");

    let controls = crate::benchmark::regression_requests();
    assert!(
        controls
            .iter()
            .all(|request| !added.contains(request.case_id()))
    );
    assert!(
        controls
            .iter()
            .any(|request| { request.operation_name() == "add" && request.fixture().is_empty() })
    );
}

#[test]
fn arithmetic_literal_public_panel_is_the_scheduled_rows() {
    let requests = crate::benchmark::arithmetic_literal_requests(128, 8);
    let rows = all_rows();
    assert_eq!(requests.len(), 320 + 192);
    assert_eq!(requests.len(), rows.len());
    for (request, item) in requests.iter().zip(&rows) {
        let ticket = request.timing().unwrap();
        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), item.operation);
        assert_eq!(ticket.scope(), item.scope);
        assert_eq!((ticket.iterations(), ticket.warmup()), (128, 8));
        assert_eq!(
            (ticket.workers(), ticket.tracking()),
            (item.workers, item.tracking)
        );
        assert!(!request.fixture().is_empty(), "{}", item.case_id);
    }
}
