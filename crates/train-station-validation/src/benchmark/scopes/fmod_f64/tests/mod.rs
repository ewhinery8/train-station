//! The frozen F64 `fmod` literal rows: schedule, identity, legality and both clocks.

pub(super) mod div_floor;
pub(super) mod remainder;
pub(super) mod remainder_integer;

use std::collections::BTreeSet;

use super::grid;
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal};
use crate::worker::{TimingPattern, TimingScope, WorkerOutcome};

const PANELS: [&str; 6] = [
    "varied",
    "huge",
    "mixed8",
    "mixed128",
    "subnormal",
    "special",
];
const GRANTS: [&str; 2] = ["serial", "workers4"];

/// The frozen rows written out independently of the generator.
fn frozen_ids(clock: &str) -> BTreeSet<String> {
    let backward = clock == "fb";
    let mut ids = BTreeSet::new();
    let mut add = |layout: &str, panels: &[&str]| {
        for panel in panels {
            for grant in GRANTS {
                ids.insert(format!("fmod-f64-{clock}-{layout}-{panel}-{grant}"));
            }
        }
    };
    let every_panel: &[&str] = if backward { &PANELS[..1] } else { &PANELS };
    add("n9", every_panel);
    add("n65537", every_panel);
    for layout in ["row", "splat", "general"] {
        add(layout, &PANELS[..1]);
    }
    if !backward {
        add("transposed64", &PANELS[..1]);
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
fn the_grid_is_exactly_the_frozen_size_layout_panel_and_worker_rows() {
    for (scope, clock, count, tracking) in [
        (TimingScope::ForwardWarm, "fw", 2 * 6 * 2 + 4 * 2, 0),
        (TimingScope::ForwardBackward, "fb", (2 + 3) * 2, 3),
    ] {
        let items = rows(scope);
        let ids: BTreeSet<String> = items.iter().map(|item| item.case_id.clone()).collect();
        assert_eq!(items.len(), count, "{clock}");
        assert_eq!(ids.len(), items.len(), "{clock}");
        assert_eq!(ids, frozen_ids(clock), "{clock}");
        for item in &items {
            assert_eq!(item.operation, "fmod", "{}", item.case_id);
            assert_eq!(item.scope, scope);
            assert_eq!(item.tracking, tracking, "{}", item.case_id);
            assert_eq!(item.pattern, TimingPattern::Repeated, "{}", item.case_id);
            assert_eq!(item.fanout, 0);
            assert!(item.workers == 1 || item.workers == 4, "{}", item.case_id);
            assert_eq!(
                item.workers == 1,
                item.case_id.ends_with("-serial"),
                "{}",
                item.case_id
            );
            assert!(item.literal.is_some(), "{}", item.case_id);
        }
    }
}

#[test]
fn only_the_forward_and_finite_backward_clocks_request_the_rows() {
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
    // The transposed view stays forward-only and the backward rows use the varied panel only.
    assert!(
        backward_rows()
            .iter()
            .all(|item| !item.case_id.contains("transposed") && item.case_id.contains("-varied-"))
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
        .map(|&n| u64::from(n))
        .product()
}

#[test]
fn every_row_encodes_f64_operands_on_the_literal_wire() {
    let mut strided = 0;
    for item in all_rows() {
        let encoded = Literal::of(&item).unwrap().encode(&item).unwrap();
        assert!(encoded.len() < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame());
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        assert_eq!(request.fixture(), encoded, "{}", item.case_id);
        assert_eq!(request.timing().unwrap().scope(), item.scope);
        assert_eq!(request.timing().unwrap().tracking(), item.tracking);
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
        assert!(fixture.bases().iter().all(|base| base.dtype() == "f64"));
        let is_strided = item.case_id.contains("transposed64");
        let unit_stride_last = fixture.tensors()[0].byte_strides().last() == Some(&8);
        assert_eq!(unit_stride_last, !is_strided, "{}", item.case_id);
        assert_eq!(
            item.shape_class() == "strided",
            is_strided,
            "{}",
            item.case_id
        );
        strided += usize::from(is_strided);
    }
    assert_eq!(strided, 2);
}

fn divisors(item: &WorkItem) -> Vec<f64> {
    let encoded = Literal::of(item).unwrap().encode(item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    fixture.bases()[1]
        .bytes()
        .chunks(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn the_splat_row_divides_by_one_non_trivial_element_and_backward_divisors_are_finite() {
    let mut single = 0;
    for item in all_rows() {
        let values = divisors(&item);
        if DivisorClass::of(&item) == DivisorClass::Single {
            assert_eq!(values, [-5.0], "{}", item.case_id);
            single += 1;
        }
        if item.scope == TimingScope::ForwardBackward {
            // A zero or non-finite divisor would make a gradient NaN: the clock is finite-backward.
            assert!(
                values
                    .iter()
                    .all(|&value| value.is_finite() && value != 0.0),
                "{}",
                item.case_id
            );
        }
    }
    assert_eq!(single, 4);
}

#[test]
fn the_panels_are_the_frozen_f32_leaves_widened_exactly() {
    let item = forward_rows()
        .into_iter()
        .find(|item| item.case_id == "fmod-f64-fw-n9-special-serial")
        .unwrap();
    let encoded = Literal::of(&item).unwrap().encode(&item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    for role in 0..2 {
        let words: Vec<u64> = fixture.bases()[role]
            .bytes()
            .chunks(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(words.len(), 9);
        for (index, &word) in words.iter().enumerate() {
            let leaf = TimingPattern::FmodSpecial.input_value(role, index);
            if leaf.is_nan() {
                assert!(f64::from_bits(word).is_nan(), "{role} {index}");
            } else {
                assert_eq!(f64::from_bits(word), f64::from(leaf), "{role} {index}");
            }
        }
    }
}

#[test]
fn the_candidate_clock_times_every_forward_row_to_its_exact_output() {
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
            output_elements(&item) * 8,
            "{}",
            item.case_id
        );
    }
}

/// The output plus the dividend and divisor gradients, each in the operand's own shape.
fn backward_bytes(item: &WorkItem) -> u64 {
    8 * (output_elements(item)
        + operand_elements(item.rank_a, item.dims_a)
        + operand_elements(item.rank_b, item.dims_b))
}

#[test]
fn the_candidate_clock_times_every_backward_row_to_its_output_and_gradients() {
    let registry = crate::worker::CandidateRegistry::seed().unwrap();
    for item in backward_rows() {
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
        assert!(
            !facts.reused_ready() && !facts.materialized_inside(),
            "{}",
            item.case_id
        );
        assert_eq!(
            facts.output_bytes(),
            backward_bytes(&item),
            "{}",
            item.case_id
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn the_native_clock_times_every_row_to_its_exact_output() {
    for item in all_rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert!(facts.fence_observed(), "{}", item.case_id);
        let expected = if item.scope == TimingScope::ForwardBackward {
            backward_bytes(&item)
        } else {
            output_elements(&item) * 8
        };
        assert_eq!(facts.output_bytes(), expected, "{}", item.case_id);
    }
}

#[test]
fn the_schedule_adds_only_these_rows_and_keeps_every_other_fmod_row() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items = crate::benchmark::scopes::schedule(
        &hardware,
        &[TimingScope::ForwardWarm, TimingScope::ForwardBackward],
    );
    let literal: Vec<_> = items.iter().filter(|item| item.literal.is_some()).collect();
    let added: Vec<_> = literal
        .iter()
        .filter(|item| item.operation == "fmod")
        .map(|item| item.case_id.clone())
        .collect();
    let expected: Vec<_> = all_rows().into_iter().map(|item| item.case_id).collect();
    let mut sorted = added.clone();
    sorted.sort();
    let mut expected_sorted = expected.clone();
    expected_sorted.sort();
    assert_eq!(sorted, expected_sorted);
    assert_eq!(added.len(), 32 + 10);

    // The new ids are unique and collide with no other scheduled row (the generated rows reuse
    // an id across scopes, so uniqueness is asserted for these rows only).
    let new_ids: BTreeSet<_> = expected.iter().collect();
    assert_eq!(new_ids.len(), expected.len());
    assert_eq!(
        items
            .iter()
            .filter(|item| new_ids.contains(&item.case_id))
            .count(),
        expected.len()
    );

    // Generated F32 `fmod` and `fmod_int` rows keep their name, fixture and tracking.
    for item in items
        .iter()
        .filter(|item| matches!(item.operation, "fmod" | "fmod_int"))
        .filter(|item| item.literal.is_none())
    {
        assert!(
            crate::benchmark::timing::request(item, (1, 0, 0))
                .fixture()
                .is_empty(),
            "{}",
            item.case_id
        );
    }
    // Explicit literals are `div_trunc`, F64 `fmod`, and the same-dtype arithmetic rows.
    assert!(literal.iter().all(|item| {
        matches!(
            item.operation,
            "fmod" | "div_trunc" | "add" | "sub" | "mul" | "div"
        )
    }));

    // The new rows are not part of the frozen regression control set.
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|request| request.fixture().is_empty() || request.operation_name() != "fmod")
    );
}

#[test]
fn the_public_panels_are_the_literal_rows_and_the_small_unchanged_controls() {
    let literal = crate::benchmark::fmod_literal_requests(128, 8);
    let rows = all_rows();
    assert_eq!(literal.len(), 32 + 10);
    for (request, item) in literal.iter().zip(&rows) {
        let ticket = request.timing().unwrap();
        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), "fmod");
        assert_eq!(ticket.scope(), item.scope);
        assert_eq!((ticket.iterations(), ticket.warmup()), (128, 8));
        assert_eq!(
            (ticket.workers(), ticket.tracking()),
            (item.workers, item.tracking)
        );
        assert!(
            !request.fixture().is_empty(),
            "{} lost its literal",
            item.case_id
        );
    }

    let controls = crate::benchmark::fmod_control_requests(128, 8);
    assert!(!controls.is_empty());
    for request in &controls {
        assert!(matches!(request.operation_name(), "fmod" | "fmod_int"));
        assert!(
            request.fixture().is_empty(),
            "{} control carries a literal",
            request.case_id()
        );
        assert!(!request.case_id().contains("large"));
    }
    for operation in ["fmod", "fmod_int"] {
        assert!(
            controls
                .iter()
                .any(|request| request.operation_name() == operation),
            "{operation} has no control row"
        );
    }
    assert!(
        controls
            .iter()
            .any(|request| { request.timing().unwrap().scope() == TimingScope::ForwardBackward })
    );
}
