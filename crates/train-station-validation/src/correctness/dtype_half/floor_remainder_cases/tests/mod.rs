//! The case and ledger set covers every floor `remainder` fixture once and every plain-operand
//! fixture's seeds once, classifies each against the native lane, and the engine's forward and
//! gradient gates reject planted faults.

use std::collections::HashSet;

use super::{
    cases, fixtures, forces_path, has_native_gradient, has_vjps, ledger_rows, named, result_dtype,
    seed_of,
};
use crate::correctness::{CheckKind, ObligationKind};

#[test]
fn floor_remainder_cases_discharge_one_obligation_per_case() {
    let rows = ledger_rows();
    let cases = cases();
    let vjps: usize = fixtures()
        .iter()
        .filter(|fixture| has_vjps(fixture))
        .map(|fixture| fixture.vjps.len())
        .sum();
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), fixtures().len() + vjps);
    let row_ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    let case_ids: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(row_ids.len(), rows.len());
    assert_eq!(case_ids.len(), cases.len());
    for case in &cases {
        assert_eq!(case.family, "remainder");
        assert_eq!(case.path, "remainder_cpu_scalar");
        assert_eq!(case.contract.name(), "remainder");
        assert_eq!(case.contract.dtype_names(), ["f32", "f64", "f16", "bf16"]);
        assert!(!case.gap && case.force_path.is_none());
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character)),
            "{} must be a safe artifact name",
            case.case_id
        );
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(row_ids.contains(case.obligation_ids[0].as_str()));
        assert!(named(&case.scenario).is_some(), "{}", case.scenario);
        assert_eq!(forces_path(case), case.derivative_order == 0);
        // The cotangent has the result's dtype: F32 values, or F64 values for an F64 result.
        let dtype = result_dtype(case).unwrap();
        assert_eq!(
            (case.seed.is_some(), case.seed_wide.is_some()),
            (
                case.derivative_order == 1 && dtype == "f32",
                case.derivative_order == 1 && dtype == "f64"
            ),
            "{}",
            case.case_id
        );
    }
    for dtype in ["f32", "f64"] {
        for order in [0, 1] {
            assert!(
                rows.iter()
                    .any(|row| row.dtype() == dtype && row.derivative_order() == order)
            );
        }
    }
    assert!(
        rows.iter()
            .all(|row| row.kind() == ObligationKind::SupportedDomain)
    );
}

/// The only plain-operand fixture without seeded cases is the empty F64 result, which the worker
/// wire cannot seed (it reads an empty seed as F32).
#[test]
fn floor_remainder_seeds_every_plain_fixture_but_the_empty_f64_result() {
    let skipped: Vec<_> = fixtures()
        .iter()
        .filter(|fixture| !fixture.vjps.is_empty() && !has_vjps(fixture))
        .map(|fixture| fixture.name.as_str())
        .collect();
    assert_eq!(skipped, ["floor_remainder_f64_ieee_tail0"]);
}

#[test]
fn floor_remainder_checks_follow_the_native_lane() {
    for case in cases() {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let wanted: &[CheckKind] = match vjp {
            Some(vjp) if has_native_gradient(vjp) => &[
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
            ],
            Some(_) => &[CheckKind::GradientState, CheckKind::GradientOracle],
            None if fixture.native().is_some() => &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ],
            None => &[CheckKind::AccuracyOracle],
        };
        assert_eq!(case.checks, wanted, "{}", case.case_id);
    }
    // Only the fixtures holding an overflowing quotient stand on the independent forward alone.
    let independent = fixtures()
        .iter()
        .filter(|fixture| fixture.native().is_none())
        .count();
    assert_eq!(independent, 16);
}

#[test]
fn floor_remainder_vjp_cases_track_exactly_the_floating_operands() {
    let mut vjp_cases = 0;
    for case in cases().iter().filter(|case| case.derivative_order == 1) {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let vjp = vjp.unwrap();
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            let cotangent = [&vjp.dividend, &vjp.divisor][slot];
            assert_eq!(
                tensor.leaf_id().is_some(),
                cotangent.is_some(),
                "{}",
                case.case_id
            );
        }
        assert_eq!(case.fixture.bases(), fixture.fixture.bases());
        assert!(has_vjps(fixture));
        vjp_cases += 1;
    }
    assert!(vjp_cases > 0);
}

#[test]
fn floor_remainder_seed_values_are_the_seed_bytes_exactly() {
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            let (narrow, wide) = seed_of(fixture.dtype, &vjp.seed);
            let bytes: Vec<u8> = match (narrow, wide) {
                (Some(values), None) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                (None, Some(values)) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => panic!("one seed width per dtype"),
            };
            // NaN payloads are not part of the seed contract; the special seed has none.
            assert_eq!(
                bytes,
                vjp.seed.bytes(),
                "{}:{}",
                fixture.name,
                vjp.seed_name
            );
        }
    }
}
