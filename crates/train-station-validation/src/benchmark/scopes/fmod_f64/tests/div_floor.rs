//! The frozen literal `div_floor` rows: identity, operands shared with the `fmod` and `remainder`
//! rows, exclusion from the full schedule, and the native clock. The candidate refuses them until
//! the core capability.

use std::collections::BTreeSet;

use super::super::{div_floor_grid, grid, remainder_grid};
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal, Pattern};
use crate::worker::TimingScope;

const SCOPES: [TimingScope; 2] = [TimingScope::ForwardWarm, TimingScope::ForwardBackward];

fn rows() -> Vec<WorkItem> {
    div_floor_grid(&SCOPES)
}

fn dtype_of(item: &WorkItem) -> &'static str {
    if item.case_id.starts_with("div_floor-f32-") {
        "f32"
    } else {
        "f64"
    }
}

fn width(item: &WorkItem) -> u64 {
    if dtype_of(item) == "f32" { 4 } else { 8 }
}

fn elements(rank: u8, dims: [u32; 3]) -> u64 {
    dims[..usize::from(rank)]
        .iter()
        .map(|&extent| u64::from(extent))
        .product()
}

#[cfg(feature = "libtorch-reference")]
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

#[test]
fn the_rows_are_the_fmod_f64_rows_renamed_for_f64_and_repeated_for_f32() {
    let fmod = grid(&SCOPES);
    let items = rows();
    assert_eq!(items.len(), 2 * fmod.len());
    for dtype in ["f32", "f64"] {
        let names: Vec<_> = items
            .iter()
            .filter(|item| dtype_of(item) == dtype)
            .map(|item| item.case_id.clone())
            .collect();
        let expected: Vec<_> = fmod
            .iter()
            .map(|item| {
                item.case_id
                    .replacen("fmod-f64-", &format!("div_floor-{dtype}-"), 1)
            })
            .collect();
        assert_eq!(names, expected, "{dtype}");
    }
    let ids: BTreeSet<_> = items.iter().map(|item| item.case_id.clone()).collect();
    assert_eq!(ids.len(), items.len());
    for item in &items {
        assert_eq!(item.operation, "div_floor", "{}", item.case_id);
        assert_eq!(
            item.class_name,
            format!("div_floor-{}-literal", dtype_of(item))
        );
        assert_eq!(item.fanout, 0);
        assert!(item.literal.is_some(), "{}", item.case_id);
        let backward = item.scope == TimingScope::ForwardBackward;
        assert_eq!(
            item.tracking,
            if backward { 3 } else { 0 },
            "{}",
            item.case_id
        );
        assert!(item.workers == 1 || item.workers == 4, "{}", item.case_id);
        assert_eq!(backward, item.case_id.contains("-fb-"), "{}", item.case_id);
    }
    // Forward 32 and finite backward 10 per dtype, as for `fmod`; the transposed view is forward-only.
    assert_eq!(items.len(), 2 * (32 + 10));
    assert!(
        items
            .iter()
            .filter(|item| item.scope == TimingScope::ForwardBackward)
            .all(|item| !item.case_id.contains("transposed") && item.case_id.contains("-varied-"))
    );
}

#[test]
fn a_div_floor_row_must_name_a_literal_and_only_the_fmod_panels_are_legal() {
    let panel_row = &rows()[0];
    assert!(Literal::of(panel_row).is_ok());

    let mut unnamed = panel_row.clone();
    unnamed.literal = None;
    assert!(Literal::of(&unnamed).is_err());

    // A row with a non-panel pattern would silently time ones or generic values.
    let mut generic = panel_row.clone();
    generic.literal = Some(Literal::new(["f32", "f32"], Pattern::Varied, 0));
    assert!(Literal::of(&generic).is_err());

    // A panel row of another operation, such as `add`, stays illegal.
    let mut other = panel_row.clone();
    other.operation = "add";
    assert!(Literal::of(&other).is_err());
}

#[test]
fn only_the_forward_and_finite_backward_clocks_request_the_rows() {
    for scope in [
        TimingScope::ForwardCold,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ProcessCold,
    ] {
        assert!(div_floor_grid(&[scope]).is_empty(), "{scope:?}");
    }
}

#[test]
fn the_f64_rows_carry_the_fmod_operand_bytes_and_the_f32_rows_the_narrowed_leaves() {
    let fmod = grid(&SCOPES);
    let f64_rows: Vec<_> = rows()
        .into_iter()
        .filter(|item| dtype_of(item) == "f64")
        .collect();
    for (div_floor, fmod) in f64_rows.iter().zip(&fmod) {
        let div_floor_request = crate::benchmark::timing::request(div_floor, (1, 0, 0));
        let fmod_request = crate::benchmark::timing::request(fmod, (1, 0, 0));
        assert_eq!(
            div_floor_request.fixture(),
            fmod_request.fixture(),
            "{}",
            div_floor.case_id
        );
    }
    let widths = |dtype: &str| -> BTreeSet<usize> {
        rows()
            .iter()
            .filter(|item| dtype_of(item) == dtype)
            .map(|item| {
                let encoded = Literal::of(item).unwrap().encode(item).unwrap();
                let fixture = crate::Fixture::decode_with(
                    &encoded,
                    crate::worker::LITERAL_BINARY_TIMING_LIMITS,
                )
                .unwrap();
                assert!(fixture.bases().iter().all(|base| base.dtype() == dtype));
                fixture
                    .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                    .unwrap();
                assert!(encoded.len() < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame());
                fixture.bases()[0].bytes().len() / elements(item.rank_a, item.dims_a) as usize
            })
            .collect()
    };
    assert_eq!(widths("f32"), BTreeSet::from([4]));
    assert_eq!(widths("f64"), BTreeSet::from([8]));
}

#[test]
fn backward_divisors_are_finite_and_the_splat_row_divides_by_one_element() {
    let mut single = 0;
    for item in rows() {
        let encoded = Literal::of(&item).unwrap().encode(&item).unwrap();
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        let values: Vec<f64> = fixture.bases()[1]
            .bytes()
            .chunks(width(&item) as usize)
            .map(|chunk| match chunk.len() {
                4 => f64::from(f32::from_le_bytes(chunk.try_into().unwrap())),
                _ => f64::from_le_bytes(chunk.try_into().unwrap()),
            })
            .collect();
        if DivisorClass::of(&item) == DivisorClass::Single {
            assert_eq!(values, [-5.0], "{}", item.case_id);
            single += 1;
        }
        if item.scope == TimingScope::ForwardBackward {
            assert!(
                values
                    .iter()
                    .all(|&value| value.is_finite() && value != 0.0),
                "{}",
                item.case_id
            );
        }
    }
    assert_eq!(single, 8);
}

/// The new rows join no full run until the candidate has the operation, and no frozen control set.
#[test]
fn the_full_schedule_and_the_regression_controls_do_not_request_div_floor() {
    let hardware = train_station::HardwareProfile::detect();
    let items = crate::benchmark::scopes::schedule(&hardware, &SCOPES);
    assert!(items.iter().all(|item| item.operation != "div_floor"));
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|request| request.operation_name() != "div_floor")
    );
    // The `fmod` rows keep exactly their frozen F64 identities.
    let fmod: Vec<_> = items
        .iter()
        .filter(|item| item.operation == "fmod" && item.literal.is_some())
        .map(|item| item.case_id.clone())
        .collect();
    assert_eq!(
        fmod,
        grid(&SCOPES)
            .into_iter()
            .map(|item| item.case_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn the_public_panel_is_the_rows_in_schedule_order_with_their_literals() {
    let requests = crate::benchmark::div_floor_literal_requests(128, 8);
    let items = rows();
    assert_eq!(requests.len(), items.len());
    for (request, item) in requests.iter().zip(&items) {
        let ticket = request.timing().unwrap();
        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), "div_floor");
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
}

/// The rows carry the `remainder` operand bytes exactly, so the later `remainder` comparison (whose
/// backward consumes `div_floor`) and `div_floor` price the same operands.
#[test]
fn the_rows_carry_the_remainder_operand_bytes_row_for_row() {
    let remainder = remainder_grid(&SCOPES);
    let items = rows();
    assert_eq!(items.len(), remainder.len());
    for (item, twin) in items.iter().zip(&remainder) {
        assert_eq!(
            item.case_id.replacen("div_floor-", "remainder-", 1),
            twin.case_id
        );
        let (floor, other) = (
            crate::benchmark::timing::request(item, (1, 0, 0)),
            crate::benchmark::timing::request(twin, (1, 0, 0)),
        );
        assert_eq!(floor.fixture(), other.fixture(), "{}", item.case_id);
        assert_eq!(floor.timing(), other.timing(), "{}", item.case_id);
    }
}

/// The complete core capability times every prepared literal row.
#[test]
fn the_candidate_times_every_row_with_the_core_capability() {
    let registry = crate::worker::CandidateRegistry::seed().unwrap();
    for item in rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        assert!(
            crate::worker::probe_candidate_timed(&registry, &request).is_ok(),
            "{}",
            item.case_id
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn the_native_clock_times_every_row_to_its_exact_output_and_gradients() {
    for item in rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let crate::worker::WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert!(facts.fence_observed(), "{}", item.case_id);
        let expected = if item.scope == TimingScope::ForwardBackward {
            width(&item)
                * (output_elements(&item)
                    + elements(item.rank_a, item.dims_a)
                    + elements(item.rank_b, item.dims_b))
        } else {
            output_elements(&item) * width(&item)
        };
        assert_eq!(facts.output_bytes(), expected, "{}", item.case_id);
    }
}
