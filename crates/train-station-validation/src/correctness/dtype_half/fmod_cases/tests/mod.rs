//! The case and ledger set covers every half `fmod` fixture once and every returning-a-half
//! fixture's seed/demand pairs once, classifies each against the capability, and verifies that
//! the engine's gradient gate rejects planted faults.

use std::collections::HashSet;

use super::{
    Disposition, cases, demands, disposition, fixtures, forces_path, has_native_gradient, has_vjps,
    ledger_rows, named, tracked,
};
use crate::correctness::half_fmod::matches_cotangent;
use crate::correctness::{CheckKind, ObligationKind};

#[test]
fn half_fmod_cases_discharge_one_obligation_per_case() {
    let rows = ledger_rows();
    let cases = cases();
    let vjps: usize = fixtures()
        .iter()
        .filter(|fixture| has_vjps(fixture))
        .map(|fixture| fixture.vjps.len() * demands(fixture).count())
        .sum();
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), 1632);
    assert_eq!(cases.len(), fixtures().len() + vjps);
    let row_ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    let case_ids: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(row_ids.len(), rows.len());
    assert_eq!(case_ids.len(), cases.len());
    for case in &cases {
        assert_eq!(case.family, "fmod");
        assert_eq!(case.path, "fmod_cpu_scalar");
        assert_eq!(case.contract.name(), "fmod");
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
        assert_eq!(case.seed.is_some(), case.derivative_order == 1);
        assert_eq!(forces_path(case), case.derivative_order == 0);
    }
    for dtype in ["f16", "bf16"] {
        for kind in [
            ObligationKind::SupportedDomain,
            ObligationKind::WorkspaceDivergence,
        ] {
            assert!(
                rows.iter()
                    .any(|row| row.kind() == kind && row.dtype() == dtype)
            );
        }
    }
}

#[test]
fn half_fmod_checks_follow_the_capability_classification() {
    let count = |wanted: Disposition| {
        fixtures()
            .iter()
            .filter(|fixture| disposition(fixture) == wanted)
            .count()
    };
    // All 372 cells return a half, including the 32 extent fixtures. Independent-only
    // rows retain the I128/U128 and twelve BF16 overflowing-F32-quotient exceptions.
    assert_eq!(
        (
            count(Disposition::NativeParity),
            count(Disposition::NativeDisagreement),
            count(Disposition::Independent),
        ),
        EXPECTED_DISPOSITIONS
    );
    for case in cases() {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let wanted: &[CheckKind] = match (vjp, disposition(fixture)) {
            (Some(vjp), _)
                if has_native_gradient(
                    vjp,
                    case.fixture
                        .tensors()
                        .iter()
                        .enumerate()
                        .fold(0, |mask, (slot, tensor)| {
                            mask | (u8::from(tensor.leaf_id().is_some()) << slot)
                        }),
                ) =>
            {
                &[
                    CheckKind::Vjp,
                    CheckKind::GradientState,
                    CheckKind::GradientOracle,
                ]
            }
            (Some(_), _) => &[CheckKind::GradientState, CheckKind::GradientOracle],
            (None, Disposition::NativeParity) => &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ],
            (None, Disposition::NativeDisagreement | Disposition::Independent) => {
                &[CheckKind::AccuracyOracle]
            }
        };
        assert_eq!(case.checks, wanted, "{}", case.case_id);
    }
}

/// The native-carried gradients that disagree with the independent cotangent are exactly the
/// divisor gradients of the BF16 I64/U64 exact integer midpoint fixtures with the signed seed.
#[test]
fn half_fmod_gradient_divergence_is_the_bf16_integer_midpoint_only() {
    let mut divergent = Vec::new();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            let carried = [&vjp.dividend, &vjp.divisor]
                .into_iter()
                .flatten()
                .all(|cotangent| cotangent.native.is_some());
            if carried && !has_native_gradient(vjp, fixture.gradient_slots()) {
                divergent.push(format!("{}:{}", fixture.name, vjp.seed_name));
            }
        }
    }
    divergent.sort();
    assert_eq!(
        divergent,
        [
            "half_fmod_i64_bf16_exact_integer_midpoint:signed",
            "half_fmod_u64_bf16_exact_integer_midpoint:signed",
        ]
    );
}

const EXPECTED_DISPOSITIONS: (usize, usize, usize) = (324, 0, 48);

#[test]
fn half_fmod_vjp_cases_track_exactly_the_floating_operands() {
    let mut vjp_cases = 0;
    let mut masks = [0usize; 4];
    for case in cases().iter().filter(|case| case.derivative_order == 1) {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let vjp = vjp.unwrap();
        let demand = case
            .scenario
            .rsplit_once("__demand_")
            .map(|(_, demand)| demand.parse::<u8>().unwrap())
            .unwrap_or(fixture.gradient_slots());
        masks[demand as usize] += 1;
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            let cotangent = [&vjp.dividend, &vjp.divisor][slot];
            assert_eq!(
                tensor.leaf_id().is_some(),
                cotangent.is_some() && demand & (1 << slot) != 0,
                "{}",
                case.case_id
            );
        }
        // The seed is the half cotangent exactly, one value per result element.
        let elements: u64 = vjp.seed.shape().iter().product();
        assert_eq!(case.seed.as_ref().unwrap().len() as u64, elements);
        assert_eq!(case.fixture.bases(), fixture.fixture.bases());
        vjp_cases += 1;
    }
    // 138 plain two-float fixtures; 120 dividend-only and 96 divisor-only fixtures.
    let mut fixture_masks = [0usize; 4];
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        fixture_masks[fixture.gradient_slots() as usize] += 1;
    }
    assert_eq!(fixture_masks, [0, 120, 96, 138]);
    assert_eq!(vjp_cases, 1260);
    assert_eq!(masks, [0, 516, 468, 276]);
    assert_eq!(
        vjp_cases,
        fixtures()
            .iter()
            .filter(|fixture| has_vjps(fixture))
            .map(|fixture| fixture.vjps.len() * demands(fixture).count())
            .sum::<usize>()
    );
    // Untracked fixtures keep every leaf off.
    assert!(fixtures().iter().all(|fixture| {
        fixture
            .fixture
            .tensors()
            .iter()
            .all(|t| t.leaf_id().is_none())
    }));
    assert_eq!(tracked(&fixtures()[0].fixture).tensors().len(), 2);
}

#[test]
fn half_fmod_gradient_gate_rejects_dtype_shape_and_value_faults() {
    let mut faults = 0;
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                let expected = &cotangent.expected;
                assert!(matches_cotangent(cotangent, cotangent.dtype, expected));
                let wrong_dtype = if cotangent.dtype == "f64" {
                    "f32"
                } else {
                    "f64"
                };
                assert!(!matches_cotangent(cotangent, wrong_dtype, expected));
                faults += 1;
            }
        }
    }
    assert!(faults > 500, "{faults}");
}
