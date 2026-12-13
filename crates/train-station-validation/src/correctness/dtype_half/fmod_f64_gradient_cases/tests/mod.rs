//! One obligation per F64 or F32-extent `fmod` gradient fixture, seed and requested-input subset.

use std::collections::HashSet;

use super::{cases, demands, fixtures, has_vjps, is_case, ledger_rows, named};
use crate::correctness::floor_remainder::{matches_cotangent, scenarios as floor_scenarios};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote, seed_cases_for};
use crate::worker::EncodedTensor;

fn doubles(tensor: &EncodedTensor) -> Vec<f64> {
    tensor
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}

#[test]
fn fmod_f64_gradient_cases_cover_every_fixture_seed_and_demand_once() {
    let rows = ledger_rows();
    let cases = cases();
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), EXPECTED_CASES);
    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), rows.len());
    let names: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(names.len(), cases.len());
    for case in &cases {
        assert_eq!(case.family, "fmod");
        assert_eq!(case.path, "fmod_cpu_scalar");
        assert_eq!(case.contract.name(), "fmod");
        assert!(is_case(&case.scenario), "{}", case.scenario);
        assert_eq!(case.derivative_order, 1);
        assert!(!case.gap && case.force_path.is_none());
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(ids.contains(case.obligation_ids[0].as_str()));
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character)),
            "{} must be a safe artifact name",
            case.case_id
        );
        let (fixture, vjp) = named(&case.scenario).unwrap();
        assert!(matches!(fixture.dtype, "f32" | "f64"));
        let demand = case
            .scenario
            .rsplit_once("__demand_")
            .unwrap()
            .1
            .parse::<u8>()
            .unwrap();
        assert!(demand & !fixture.gradient_slots() == 0);
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            assert_eq!(tensor.leaf_id().is_some(), demand & (1 << slot) != 0);
        }
        assert_eq!(case.fixture.bases(), fixture.fixture.bases());
        let count = Some(vjp.seed.shape().iter().product::<u64>() as usize);
        if fixture.dtype == "f64" {
            assert!(case.seed.is_none());
            assert_eq!(case.seed_wide.as_ref().map(Vec::len), count);
        } else {
            assert!(case.seed_wide.is_none());
            assert_eq!(case.seed.as_ref().map(Vec::len), count);
        }
        let wanted: &[CheckKind] = if fixture.native().is_some() {
            &[
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
            ]
        } else {
            &[CheckKind::GradientState, CheckKind::GradientOracle]
        };
        assert_eq!(case.checks, wanted, "{}", case.case_id);
    }
    for row in &rows {
        assert_eq!(row.kind(), ObligationKind::SupportedDomain);
        assert_eq!(row.derivative_order(), 1);
        let native = row.checks().contains(&CheckKind::Vjp);
        assert_eq!(
            row.reference(),
            if native {
                ReferenceNote::Available
            } else {
                ReferenceNote::Unavailable
            }
        );
    }
}

#[test]
fn fmod_f64_gradient_scope_keeps_the_empty_wire_limit_and_every_demand_mask() {
    let skipped: Vec<_> = fixtures()
        .iter()
        .filter(|fixture| !has_vjps(fixture))
        .map(|fixture| fixture.name.as_str())
        .collect();
    assert_eq!(skipped, EXPECTED_SKIPPED);
    let masks: usize = fixtures()
        .iter()
        .filter(|fixture| has_vjps(fixture))
        .map(|fixture| demands(fixture).count())
        .sum();
    assert!(masks > fixtures().len());
    let independent = fixtures()
        .iter()
        .filter(|fixture| has_vjps(fixture) && fixture.native().is_none())
        .count();
    assert_eq!(independent, EXPECTED_INDEPENDENT);
}

#[test]
fn fmod_cotangents_use_the_truncating_quotient_not_the_floor_quotient() {
    let floor = floor_scenarios();
    let signs = fixtures()
        .iter()
        .find(|fixture| fixture.name.ends_with("_f64_signs"))
        .unwrap();
    let floored = floor
        .iter()
        .find(|fixture| fixture.name.ends_with("_f64_signs"))
        .unwrap();
    let truncated = doubles(&signs.vjps[0].divisor.as_ref().unwrap().expected);
    let floor_based = doubles(&floored.vjps[0].divisor.as_ref().unwrap().expected);
    assert_eq!(truncated.len(), floor_based.len());
    // 7.5 / -3 truncates to -2 and floors to -3: the divisor cotangents differ exactly where the
    // quotient is negative and inexact, and the dividend cotangent (the seed) never differs.
    assert_ne!(truncated, floor_based);
    assert_eq!(
        signs.vjps[0].dividend.as_ref().unwrap().expected.bytes(),
        floored.vjps[0].dividend.as_ref().unwrap().expected.bytes()
    );
    // Row 0 is 7.5 / 3 with seed 1.5: trunc(2.5) = 2, so -1.5 * 2.
    assert_eq!(truncated[0], -3.0);
    // Row 2 is 7.5 / -3 with seed 0.5: trunc(-2.5) = -2, so -0.5 * -2.
    assert_eq!(truncated[2], 1.0);
    assert_eq!(floor_based[2], 1.5);
    // The judge is sensitive to the fault: the floor-quotient (remainder) cotangent
    // and a flipped sign are both rejected for the divisor, and the honest bytes are accepted.
    let divisor = signs.vjps[0].divisor.as_ref().unwrap();
    let wrong = &floored.vjps[0].divisor.as_ref().unwrap().expected;
    assert!(matches_cotangent(divisor, "f64", &divisor.expected));
    assert!(!matches_cotangent(divisor, "f64", wrong));
    let mut flipped = divisor.expected.bytes().to_vec();
    flipped[7] ^= 0x80;
    let flipped = EncodedTensor::new(divisor.expected.shape().to_vec(), flipped);
    assert!(!matches_cotangent(divisor, "f64", &flipped));
}

#[test]
fn fmod_f64_gradient_cases_are_never_forced_to_a_kernel_path() {
    let cases = seed_cases_for("fmod", true).unwrap();
    let gradient: Vec<_> = cases
        .iter()
        .filter(|case| is_case(&case.scenario))
        .collect();
    assert_eq!(gradient.len(), EXPECTED_CASES);
    assert!(gradient.iter().all(|case| case.force_path.is_none()));
}

#[test]
fn extent_cotangents_reject_wrong_sign_shape_dtype_and_nonfinite_class() {
    let mut counts = (0, 0, 0);
    for fixture in fixtures()
        .iter()
        .filter(|fixture| fixture.name.contains("_extent_"))
    {
        for vjp in &fixture.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                assert!(matches_cotangent(
                    cotangent,
                    cotangent.dtype,
                    &cotangent.expected
                ));
                assert!(!matches_cotangent(cotangent, "f16", &cotangent.expected));
                let mut shape = cotangent.expected.shape().to_vec();
                shape.push(1);
                let wrong_shape = EncodedTensor::new(shape, cotangent.expected.bytes().to_vec());
                assert!(!matches_cotangent(cotangent, cotangent.dtype, &wrong_shape));
                counts.0 += 1;
                let width = if cotangent.dtype == "f32" { 4 } else { 8 };
                for (position, element) in
                    cotangent.expected.bytes().chunks_exact(width).enumerate()
                {
                    let value = if width == 4 {
                        f64::from(f32::from_le_bytes(element.try_into().unwrap()))
                    } else {
                        f64::from_le_bytes(element.try_into().unwrap())
                    };
                    let mut bytes = cotangent.expected.bytes().to_vec();
                    if value.is_nan() {
                        bytes[position * width..(position + 1) * width].fill(0);
                        counts.2 += 1;
                    } else {
                        bytes[(position + 1) * width - 1] ^= 0x80;
                        counts.1 += 1;
                    }
                    let fault = EncodedTensor::new(cotangent.expected.shape().to_vec(), bytes);
                    assert!(
                        !matches_cotangent(cotangent, cotangent.dtype, &fault),
                        "{} lane {position}",
                        fixture.name
                    );
                }
            }
        }
    }
    // Ten fixtures, two seeds and two slots; 294 elements include 96 NaNs.
    assert_eq!(counts, (40, 198, 96));
}

const EXPECTED_CASES: usize = 300;
/// The empty F64 result (the worker wire carries no dtype for an empty seed) and the six
/// view-layout rows (a view operand's gradient has its storage's shape; the view family owns it).
const EXPECTED_SKIPPED: &[&str] = &[
    "fmod_f64_gradient_f64_ieee_tail0",
    "fmod_f64_gradient_f64_layout_dividend_Slice { dim: 0, start: 1, end: 18 }",
    "fmod_f64_gradient_f64_layout_dividend_Transpose { dim0: 0, dim1: 1 }",
    "fmod_f64_gradient_f64_layout_dividend_Expand { shape: [2, 3] }",
    "fmod_f64_gradient_f64_layout_divisor_Slice { dim: 0, start: 1, end: 18 }",
    "fmod_f64_gradient_f64_layout_divisor_Transpose { dim0: 0, dim1: 1 }",
    "fmod_f64_gradient_f64_layout_divisor_Expand { shape: [2, 3] }",
];
const EXPECTED_INDEPENDENT: usize = 9;
