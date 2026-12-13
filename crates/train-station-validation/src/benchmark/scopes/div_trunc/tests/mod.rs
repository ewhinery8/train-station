//! The frozen `div_trunc` literal rows: schedule, identity, legality and both clocks.

use std::collections::BTreeSet;

use super::grid;
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal};
use crate::worker::{TimingScope, WorkerOutcome};

const PATTERNS_ALL: [&str; 3] = ["varied", "mixed", "special"];
const PATTERNS_MIXED: [&str; 1] = ["mixed"];

/// The frozen layouts written out independently of the generator: (class, layout, patterns).
fn frozen_layouts() -> [(&'static str, &'static str, &'static [&'static str]); 8] {
    [
        ("a", "n9", &PATTERNS_ALL),
        ("b", "n9", &PATTERNS_ALL),
        ("a", "n65537", &PATTERNS_ALL),
        ("b", "n65537", &PATTERNS_ALL),
        ("a", "bcast-row", &PATTERNS_MIXED),
        ("a", "bcast-column", &PATTERNS_MIXED),
        ("a", "transposed64", &PATTERNS_MIXED),
        ("b", "transposed64", &PATTERNS_MIXED),
    ]
}

fn frozen_ids() -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for dtype in ["f32", "f64", "i32"] {
        for (class, layout, patterns) in frozen_layouts() {
            for pattern in patterns {
                for grant in ["serial", "workers4"] {
                    ids.insert(format!(
                        "div_trunc-{dtype}-{class}-{layout}-{pattern}-{grant}"
                    ));
                }
            }
        }
    }
    ids
}

fn forward_rows() -> Vec<WorkItem> {
    grid(&[TimingScope::ForwardWarm])
}

#[test]
fn the_grid_is_exactly_the_frozen_dtype_class_layout_pattern_and_worker_rows() {
    let items = forward_rows();
    let ids: BTreeSet<String> = items.iter().map(|item| item.case_id.clone()).collect();

    // 3 dtypes x (4 contiguous layouts x 3 patterns + 4 broadcast/strided layouts x 1) x 2 workers.
    assert_eq!(items.len(), 3 * (12 + 4) * 2);
    assert_eq!(ids.len(), items.len());
    assert_eq!(ids, frozen_ids());

    for item in &items {
        assert_eq!(item.operation, "div_trunc", "{}", item.case_id);
        assert_eq!(item.scope, TimingScope::ForwardWarm);
        assert_eq!(item.tracking, 0);
        assert_eq!(item.pattern, crate::worker::TimingPattern::Repeated);
        assert_eq!(item.fanout, 0);
        assert!(item.workers == 1 || item.workers == 4, "{}", item.case_id);
        assert_eq!(
            item.workers == 1,
            item.case_id.ends_with("-serial"),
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
        assert!(item.literal.is_some(), "{}", item.case_id);
    }
}

#[test]
fn only_forward_warm_requests_the_literal_rows() {
    for scope in [
        TimingScope::ForwardCold,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ProcessCold,
    ] {
        assert!(grid(&[scope]).is_empty(), "{scope:?}");
    }
    assert_eq!(
        grid(&[TimingScope::ForwardBackward, TimingScope::ForwardWarm]).len(),
        forward_rows().len()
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

fn width_of(item: &WorkItem) -> u64 {
    let dtype = item.case_id.split('-').nth(1).unwrap();
    if dtype == "f64" { 8 } else { 4 }
}

#[test]
fn every_row_encodes_legal_typed_operands_on_the_literal_wire() {
    let mut strided = 0;
    for item in forward_rows() {
        let dtype = item.case_id.split('-').nth(1).unwrap();
        let encoded = Literal::of(&item).unwrap().encode(&item).unwrap();
        assert!(encoded.len() < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame());
        assert_eq!(
            crate::benchmark::timing::request(&item, (1, 0, 0)).fixture(),
            encoded
        );
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
        assert!(fixture.bases().iter().all(|base| base.dtype() == dtype));

        let width = width_of(&item) as isize;
        let is_strided = item.case_id.contains("transposed64");
        let left = &fixture.tensors()[0];
        let unit_stride_last = left.byte_strides().last() == Some(&width);
        assert_eq!(unit_stride_last, !is_strided, "{}", item.case_id);
        assert_eq!(
            item.shape_class() == "strided",
            is_strided,
            "{}",
            item.case_id
        );
        strided += usize::from(is_strided);
    }
    assert_eq!(strided, 3 * 2 * 2);
}

#[test]
fn the_transposed_rows_keep_logical_values_over_a_column_major_base() {
    let item = forward_rows()
        .into_iter()
        .find(|item| item.case_id == "div_trunc-f32-a-transposed64-mixed-serial")
        .unwrap();
    let contiguous = WorkItem {
        literal: item.literal.map(|_| {
            Literal::new(
                ["f32", "f32"],
                crate::benchmark::timing::literal::Pattern::Mixed,
                0,
            )
        }),
        ..item.clone()
    };
    let decode = |item: &WorkItem| {
        let encoded = Literal::of(item).unwrap().encode(item).unwrap();
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap()
    };
    let (strided, plain) = (decode(&item), decode(&contiguous));
    assert_eq!(strided.tensors()[0].shape(), [64, 64]);
    assert_eq!(strided.tensors()[0].byte_strides(), [4, 256]);
    assert_eq!(plain.tensors()[0].byte_strides(), [256, 4]);
    for role in 0..2 {
        let (stored, logical) = (strided.bases()[role].bytes(), plain.bases()[role].bytes());
        for row in 0..64 {
            for column in 0..64 {
                let from = (row * 64 + column) * 4;
                let to = (column * 64 + row) * 4;
                assert_eq!(stored[to..to + 4], logical[from..from + 4]);
            }
        }
    }
}

fn divisors(item: &WorkItem) -> Vec<f64> {
    let encoded = Literal::of(item).unwrap().encode(item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let base = &fixture.bases()[1];
    match base.dtype() {
        "f32" => base
            .bytes()
            .chunks(4)
            .map(|chunk| f64::from(f32::from_le_bytes(chunk.try_into().unwrap())))
            .collect(),
        "f64" => base
            .bytes()
            .chunks(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
            .collect(),
        _ => base
            .bytes()
            .chunks(4)
            .map(|chunk| f64::from(i32::from_le_bytes(chunk.try_into().unwrap())))
            .collect(),
    }
}

#[test]
fn class_b_divides_by_one_non_trivial_element_and_class_a_by_a_varied_vector() {
    let (mut single, mut vector) = (0, 0);
    for item in forward_rows() {
        let values = divisors(&item);
        assert!(
            values
                .iter()
                .all(|&value| value.is_finite() && value != 0.0),
            "{}: {values:?}",
            item.case_id
        );
        if DivisorClass::of(&item) == DivisorClass::Single {
            // Dividing by 1 or -1 would time a trivial single-element class.
            assert_eq!(values.len(), 1, "{}", item.case_id);
            assert!(values[0].abs() != 1.0, "{}: {values:?}", item.case_id);
            single += 1;
        } else {
            let mut distinct = values.clone();
            distinct.sort_by(f64::total_cmp);
            distinct.dedup();
            assert!(distinct.len() > 2, "{}", item.case_id);
            vector += 1;
        }
    }
    assert_eq!(
        (single, vector),
        (3 * 2 * (3 + 3 + 1), 3 * 2 * (3 + 3 + 2 + 1))
    );
}

fn expected_bytes(item: &WorkItem) -> u64 {
    output_elements(item) * width_of(item)
}

#[test]
fn the_candidate_clock_times_every_row_to_its_exact_output() {
    let registry = crate::worker::CandidateRegistry::seed().unwrap();
    for item in forward_rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_candidate_timed(&registry, &request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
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
            expected_bytes(&item),
            "{}",
            item.case_id
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn the_native_clock_times_every_row_to_its_exact_output() {
    for item in forward_rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert!(facts.fence_observed(), "{}", item.case_id);
        assert_eq!(
            facts.output_bytes(),
            expected_bytes(&item),
            "{}",
            item.case_id
        );
    }
}

#[test]
fn the_schedule_adds_only_these_rows_and_keeps_the_frozen_controls() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items = crate::benchmark::scopes::schedule(&hardware, &[TimingScope::ForwardWarm]);

    let literal_rows = items
        .iter()
        .filter(|item| item.operation == "div_trunc")
        .count();
    assert_eq!(literal_rows, forward_rows().len());

    // The generated-fixture I32 row keeps its name, default wire, tracking and no literal.
    let integer: Vec<_> = items
        .iter()
        .filter(|item| item.operation == "div_trunc_int")
        .collect();
    assert_eq!(integer.len(), 3 * 2 + 1);
    for item in integer {
        assert!(
            item.literal.is_none() && item.tracking == 0,
            "{}",
            item.case_id
        );
        assert!(
            crate::benchmark::timing::request(item, (1, 0, 0))
                .fixture()
                .is_empty()
        );
    }

    // Comparisons keep an empty `literal` field (ones are filled at encode). Generated `add`/`div`
    // rows stay empty; the same-dtype literal rows are the `arithmetic-literal` lineage.
    for item in items.iter().filter(|item| {
        matches!(item.operation, "eq" | "ne" | "lt" | "le" | "gt" | "ge")
            || (matches!(item.operation, "add" | "div") && item.class_name != "arithmetic-literal")
    }) {
        assert!(item.literal.is_none(), "{}", item.case_id);
    }

    // The new rows are not part of the frozen regression control set.
    let controls = crate::benchmark::regression_requests();
    assert!(
        controls
            .iter()
            .all(|request| request.operation_name() != "div_trunc")
    );
    assert!(
        controls
            .iter()
            .any(|request| request.operation_name() == "div_trunc_int")
    );
}

#[test]
fn the_public_panel_requests_are_the_scheduled_rows_with_the_requested_budget() {
    let requests = crate::benchmark::div_trunc_literal_requests(128, 8);
    let rows = forward_rows();
    assert_eq!(requests.len(), 96);
    assert_eq!(requests.len(), rows.len());
    for (request, item) in requests.iter().zip(&rows) {
        let ticket = request.timing().unwrap();
        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), "div_trunc");
        assert_eq!(ticket.scope(), TimingScope::ForwardWarm);
        assert_eq!((ticket.iterations(), ticket.warmup()), (128, 8));
        assert_eq!((ticket.workers(), ticket.tracking()), (item.workers, 0));
        assert!(
            !request.fixture().is_empty(),
            "{} lost its literal",
            item.case_id
        );
    }
}
