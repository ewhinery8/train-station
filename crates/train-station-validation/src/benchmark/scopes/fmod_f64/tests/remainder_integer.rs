//! The frozen forward-only integer literal `remainder` rows: identity, operands shared with the
//! `fmod` panels narrowed to the integer dtype, exclusion from the full schedule, and the native
//! clock. The candidate times them since the core integer capability.

use std::collections::BTreeSet;

use super::super::{remainder_grid, remainder_integer_grid};
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal, Pattern};
use crate::worker::TimingScope;

const DTYPES: [&str; 5] = ["i8", "u8", "i16", "i32", "i64"];

fn rows() -> Vec<WorkItem> {
    remainder_integer_grid(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
}

fn dtype_of(item: &WorkItem) -> &'static str {
    DTYPES
        .into_iter()
        .find(|dtype| item.case_id.starts_with(&format!("remainder-{dtype}-")))
        .unwrap_or_else(|| panic!("{} names no integer dtype", item.case_id))
}

fn width(dtype: &str) -> usize {
    match dtype {
        "i8" | "u8" => 1,
        "i16" => 2,
        "i32" => 4,
        _ => 8,
    }
}

fn elements(rank: u8, dims: [u32; 3]) -> u64 {
    dims[..usize::from(rank)]
        .iter()
        .map(|&extent| u64::from(extent))
        .product()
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

/// The operand values of one tensor of a row, widened to `i128` (little endian, signed or not).
fn values(item: &WorkItem, role: usize) -> Vec<i128> {
    let encoded = Literal::of(item).unwrap().encode(item).unwrap();
    let fixture =
        crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let dtype = dtype_of(item);
    let signed = dtype.starts_with('i');
    fixture.bases()[role]
        .bytes()
        .chunks(width(dtype))
        .map(|chunk| {
            let mut word = [0u8; 16];
            word[..chunk.len()].copy_from_slice(chunk);
            let raw = i128::from_le_bytes(word);
            let bits = 8 * chunk.len();
            if signed && raw >> (bits - 1) & 1 == 1 {
                raw - (1i128 << bits)
            } else {
                raw
            }
        })
        .collect()
}

#[test]
fn the_rows_are_the_forward_fmod_panel_layouts_repeated_for_five_integer_dtypes() {
    let items = rows();
    // Forward 32 per dtype, as for the floating rows; no finite backward exists for an integer.
    assert_eq!(items.len(), DTYPES.len() * 32);
    let floating = remainder_grid(&[TimingScope::ForwardWarm]);
    for dtype in DTYPES {
        let names: Vec<_> = items
            .iter()
            .filter(|item| dtype_of(item) == dtype)
            .map(|item| item.case_id.clone())
            .collect();
        let expected: Vec<_> = floating
            .iter()
            .filter(|item| item.case_id.starts_with("remainder-f32-"))
            .map(|item| {
                item.case_id
                    .replacen("remainder-f32-", &format!("remainder-{dtype}-"), 1)
            })
            .collect();
        assert_eq!(names, expected, "{dtype}");
    }
    let ids: BTreeSet<_> = items.iter().map(|item| item.case_id.clone()).collect();
    assert_eq!(ids.len(), items.len());
    for item in &items {
        assert_eq!(item.operation, "remainder", "{}", item.case_id);
        assert_eq!(
            item.class_name,
            format!("remainder-{}-literal", dtype_of(item))
        );
        assert_eq!(item.scope, TimingScope::ForwardWarm, "{}", item.case_id);
        assert_eq!((item.tracking, item.fanout), (0, 0), "{}", item.case_id);
        assert!(item.workers == 1 || item.workers == 4, "{}", item.case_id);
        assert!(item.case_id.contains("-fw-"), "{}", item.case_id);
        assert!(item.literal.is_some(), "{}", item.case_id);
    }
    // No integer dtype outside the five native-answerable ones (bool, u16, u32, u64, 128-bit).
    assert!(items.iter().all(|item| {
        !["-bool-", "-u16-", "-u32-", "-u64-"]
            .iter()
            .any(|name| item.case_id.contains(name))
    }));
}

#[test]
fn only_the_forward_clock_requests_the_rows() {
    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::ForwardCold,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ProcessCold,
    ] {
        assert!(remainder_integer_grid(&[scope]).is_empty(), "{scope:?}");
    }
    assert!(remainder_integer_grid(&[]).is_empty());
}

#[test]
fn an_integer_remainder_row_must_name_a_literal_and_only_the_fmod_panels_are_legal() {
    let panel_row = &rows()[0];
    assert!(Literal::of(panel_row).is_ok());

    let mut unnamed = panel_row.clone();
    unnamed.literal = None;
    assert!(Literal::of(&unnamed).is_err());

    // A non-panel pattern would silently time generic values.
    let mut generic = panel_row.clone();
    generic.literal = Some(Literal::new(["i32", "i32"], Pattern::Varied, 0));
    assert!(Literal::of(&generic).is_err());

    // A panel row of another operation stays illegal.
    let mut other = panel_row.clone();
    other.operation = "add";
    assert!(Literal::of(&other).is_err());
}

/// Every divisor is non-zero (a zero divisor is a failing row, never timed) and, for a signed
/// dtype, never `-1`; both operand signs occur on the signed rows, so the floor correction is
/// timed on its taken and its untaken side.
#[test]
fn divisors_are_never_zero_or_minus_one_and_signed_rows_mix_signs() {
    let mut negative_dividend = BTreeSet::new();
    let mut negative_divisor = BTreeSet::new();
    let mut single = 0;
    for item in rows() {
        let dtype = dtype_of(&item);
        let dividends = values(&item, 0);
        let divisors = values(&item, 1);
        assert_eq!(
            dividends.len() as u64,
            elements(item.rank_a, item.dims_a),
            "{}",
            item.case_id
        );
        assert!(
            divisors.iter().all(|&divisor| divisor.abs() >= 2),
            "{}",
            item.case_id
        );
        if DivisorClass::of(&item) == DivisorClass::Single {
            let expected = if dtype.starts_with('i') { -5 } else { 5 };
            assert_eq!(divisors, [expected], "{}", item.case_id);
            single += 1;
        }
        if dtype.starts_with('u') {
            assert!(dividends.iter().chain(&divisors).all(|&value| value >= 0));
        }
        if dividends.iter().any(|&value| value < 0) {
            negative_dividend.insert(dtype);
        }
        if divisors.iter().any(|&value| value < 0) {
            negative_divisor.insert(dtype);
        }
    }
    assert_eq!(single, 10);
    for dtype in ["i8", "i16", "i32", "i64"] {
        assert!(negative_dividend.contains(dtype), "{dtype} dividends");
        assert!(negative_divisor.contains(dtype), "{dtype} divisors");
    }
    assert!(!negative_dividend.contains("u8") && !negative_divisor.contains("u8"));
}

#[test]
fn every_row_encodes_typed_operands_within_the_literal_wire() {
    for item in rows() {
        let dtype = dtype_of(&item);
        let encoded = Literal::of(&item).unwrap().encode(&item).unwrap();
        assert!(encoded.len() < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame());
        let fixture =
            crate::Fixture::decode_with(&encoded, crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap();
        assert!(fixture.bases().iter().all(|base| base.dtype() == dtype));
        fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();
        assert_eq!(
            fixture.bases()[0].bytes().len() as u64,
            width(dtype) as u64 * elements(item.rank_a, item.dims_a),
            "{}",
            item.case_id
        );
    }
}

/// The rows join no full run until the candidate has the capability, and none of the frozen
/// control sets: the `fmod_int` identities of `schedule` are untouched.
#[test]
fn the_full_schedule_and_the_regression_controls_do_not_request_integer_remainder() {
    let hardware = train_station::HardwareProfile::detect();
    let scopes = [TimingScope::ForwardWarm, TimingScope::ForwardBackward];
    let items = crate::benchmark::scopes::schedule(&hardware, &scopes);
    assert!(items.iter().all(|item| item.operation != "remainder"));
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|request| request.operation_name() != "remainder")
    );
    // The truncating integer control keeps its frozen generated rows (no literal, I32 panel).
    let control: Vec<_> = items
        .iter()
        .filter(|item| item.operation == "fmod_int")
        .collect();
    assert_eq!(control.len(), 7);
    assert!(control.iter().all(|item| item.literal.is_none()));
}

#[test]
fn the_public_panel_is_the_rows_in_schedule_order_with_their_literals() {
    let requests = crate::benchmark::remainder_integer_literal_requests(128, 8);
    let items = rows();
    assert_eq!(requests.len(), items.len());
    for (request, item) in requests.iter().zip(&items) {
        let ticket = request.timing().unwrap();
        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), "remainder");
        assert_eq!(ticket.scope(), TimingScope::ForwardWarm);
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

/// The candidate has the integer `remainder` body, so each integer row is timed to its
/// exact output bytes.
#[test]
fn the_candidate_times_every_row_to_its_exact_output() {
    let registry = crate::worker::CandidateRegistry::seed().unwrap();
    for item in rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_candidate_timed(&registry, &request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let crate::worker::WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert_eq!(
            facts.output_bytes(),
            output_elements(&item) * width(dtype_of(&item)) as u64,
            "{}",
            item.case_id
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn the_native_clock_times_every_row_to_its_exact_output() {
    for item in rows() {
        let request = crate::benchmark::timing::request(&item, (1, 0, 0));
        let outcome = crate::worker::probe_native_timed(&request)
            .unwrap_or_else(|error| panic!("{}: {error}", item.case_id));
        let crate::worker::WorkerOutcome::Timed { facts, .. } = outcome else {
            panic!("{} returned no timing facts", item.case_id);
        };
        assert!(facts.fence_observed(), "{}", item.case_id);
        assert_eq!(
            facts.output_bytes(),
            output_elements(&item) * width(dtype_of(&item)) as u64,
            "{}",
            item.case_id
        );
    }
}
