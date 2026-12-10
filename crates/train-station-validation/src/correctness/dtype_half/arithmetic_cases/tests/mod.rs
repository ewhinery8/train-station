//! The case and ledger set covers every half `add`/`sub`/`mul`/`div` fixture once and every accepted
//! fixture's seeds once, classifies each against the capability, and the engine's gradient gate
//! rejects planted faults.

use std::collections::HashSet;

use super::{
    Arithmetic, Disposition, cases, disposition, fixtures, forces_path, has_native_gradient,
    has_vjps, is_fixture_case, label, ledger_rows, named,
};
use crate::correctness::dtype_half::arithmetic::Incumbent;
use crate::correctness::dtype_half::quotient::Rounding;
use crate::correctness::{CheckKind, ObligationKind};

const OPERATIONS: [Arithmetic; 4] = Arithmetic::ALL;

fn all_cases() -> Vec<crate::correctness::cases::SeedCase> {
    OPERATIONS.into_iter().flat_map(cases).collect()
}

#[test]
fn half_arithmetic_cases_discharge_one_obligation_per_case() {
    let rows = ledger_rows();
    let cases = all_cases();
    let vjps: usize = OPERATIONS
        .into_iter()
        .flat_map(fixtures)
        .filter(|fixture| has_vjps(fixture))
        .map(|fixture| fixture.vjps.len())
        .sum();
    let forward: usize = OPERATIONS.into_iter().map(|op| fixtures(op).len()).sum();

    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), forward + vjps);

    let row_ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    let case_ids: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(row_ids.len(), rows.len());
    assert_eq!(case_ids.len(), cases.len());

    for case in &cases {
        assert!(["add", "sub", "mul", "div"].contains(&case.family.as_str()));
        assert_eq!(case.path, format!("{}_cpu_scalar", case.family));
        assert_eq!(case.contract.name(), case.family);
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
        assert!(is_fixture_case(case));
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

/// Native parity / native disagreement / independent only / refused per operation.
const EXPECTED_DISPOSITIONS: [(usize, usize, usize, usize); 4] = [
    (304, 2, 36, 0),
    (282, 2, 36, 22),
    (298, 2, 42, 0),
    (300, 2, 42, 0),
];

#[test]
fn half_arithmetic_checks_follow_the_capability_classification() {
    for (operation, expected) in OPERATIONS.into_iter().zip(EXPECTED_DISPOSITIONS) {
        let count = |wanted: Option<Disposition>| {
            fixtures(operation)
                .iter()
                .filter(|fixture| disposition(fixture) == wanted)
                .count()
        };
        assert_eq!(
            (
                count(Some(Disposition::NativeParity)),
                count(Some(Disposition::NativeDisagreement)),
                count(Some(Disposition::Independent)),
                count(None),
            ),
            expected,
            "{operation:?}"
        );
    }

    for case in all_cases() {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let wanted: &[CheckKind] = match (vjp, disposition(fixture)) {
            (Some(vjp), _) if has_native_gradient(vjp) => &[
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
            ],
            (Some(_), _) => &[CheckKind::GradientState, CheckKind::GradientOracle],
            (None, Some(Disposition::NativeParity)) => &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ],
            (None, Some(_)) => &[CheckKind::AccuracyOracle],
            (None, None) => &[CheckKind::ExpectedError],
        };
        assert_eq!(case.checks, wanted, "{}", case.case_id);
    }
}

/// The native disagreements are exactly the BF16 I64/U64 exact integer midpoint fixtures, where
/// LibTorch converts through F32 and rounds twice.
#[test]
fn half_arithmetic_forward_divergence_is_the_bf16_integer_midpoint_only() {
    for operation in OPERATIONS {
        let mut divergent: Vec<_> = fixtures(operation)
            .iter()
            .filter(|fixture| disposition(fixture) == Some(Disposition::NativeDisagreement))
            .map(|fixture| fixture.name.clone())
            .collect();
        divergent.sort();
        let name = operation.name();
        assert_eq!(
            divergent,
            [
                format!("half_{name}_i64_bf16_exact_integer_midpoint"),
                format!("half_{name}_u64_bf16_exact_integer_midpoint"),
            ]
        );
    }
}

/// The refused fixtures are exactly the Bool subtractions: expected-error cases of the dtype
/// kind, without a result tensor, seed or gradient case.
#[test]
fn half_arithmetic_refusals_are_the_bool_subtractions_only() {
    for case in all_cases() {
        let (fixture, _) = named(&case.scenario).unwrap();
        let bool_operand = fixture
            .fixture
            .bases()
            .iter()
            .any(|base| base.dtype() == "bool");
        let refused = case.family == "sub" && bool_operand;
        assert_eq!(case.expected_error, refused, "{}", case.case_id);
        assert_eq!(fixture.expected.is_none(), refused, "{}", case.case_id);

        if refused {
            assert_eq!(
                case.expected_error_kind,
                Some(train_station::ErrorKind::Dtype)
            );
            assert_eq!(case.derivative_order, 0);
        } else {
            assert_eq!(case.expected_error_kind, None);
        }
    }

    let refused = fixtures(Arithmetic::Sub)
        .iter()
        .filter(|fixture| fixture.expected.is_none())
        .count();
    assert_eq!(refused, 22);
    assert!(
        fixtures(Arithmetic::Add)
            .iter()
            .all(|f| f.expected.is_some())
    );
}

/// Every native-carried gradient equals the independent cotangent except the signed-seed
/// cotangents of the `mul` and true `div` BF16 I64/U64 exact integer midpoint fixtures: those
/// cotangents multiply or divide by the converted integer, which LibTorch rounds twice. `add` and
/// `sub` cotangents never read it.
#[test]
fn half_arithmetic_native_gradients_equal_the_independent_cotangents_except_the_midpoints() {
    let mut divergent = Vec::new();
    for operation in OPERATIONS {
        for fixture in fixtures(operation)
            .iter()
            .filter(|fixture| has_vjps(fixture))
        {
            for vjp in &fixture.vjps {
                let carried = [&vjp.first, &vjp.second]
                    .into_iter()
                    .flatten()
                    .all(|cotangent| cotangent.native.is_some());
                assert_eq!(
                    carried,
                    fixture.native.is_some(),
                    "{}:{} native witness availability",
                    fixture.name,
                    vjp.seed_name
                );

                if carried && !has_native_gradient(vjp) {
                    divergent.push(format!("{}:{}", fixture.name, vjp.seed_name));
                }
            }
        }
    }

    divergent.sort();
    assert_eq!(
        divergent,
        [
            "half_div_i64_bf16_exact_integer_midpoint:signed",
            "half_div_u64_bf16_exact_integer_midpoint:signed",
            "half_mul_i64_bf16_exact_integer_midpoint:signed",
            "half_mul_u64_bf16_exact_integer_midpoint:signed",
        ]
    );
}

/// The original-scalar cells are the fixtures whose single-element second operand ATen's `mul`
/// and `div` kernels read by its original value: 25 and 27 of them, each its own class, and each
/// a registered forward case judged by the original-value result, which differs from the
/// half-converted one the pre-switch core returned.
#[test]
fn half_arithmetic_original_scalar_cells_are_their_own_class() {
    for (operation, wanted) in [(Arithmetic::Mul, 25), (Arithmetic::Div, 27)] {
        let cells: Vec<_> = fixtures(operation)
            .iter()
            .filter(|fixture| matches!(fixture.incumbent, Incumbent::ConvertedScalar(_)))
            .collect();
        assert_eq!(cells.len(), wanted, "{operation:?}");
        let registered = cases(operation);
        for cell in cells {
            assert_eq!(cell.rounding, Rounding::SingleElement, "{}", cell.name);
            assert!(cell.expected.is_some(), "{}", cell.name);
            assert!(
                registered.iter().any(|case| {
                    case.derivative_order == 0 && case.scenario == label(&cell.name)
                }),
                "{}",
                cell.name
            );
        }

        // Add and sub read converted operands everywhere.
        for other in [Arithmetic::Add, Arithmetic::Sub] {
            assert!(fixtures(other).iter().all(|fixture| {
                !matches!(fixture.incumbent, Incumbent::ConvertedScalar(_))
                    && fixture.rounding == Rounding::General
            }));
        }
    }
}

#[test]
fn half_arithmetic_vjp_cases_track_exactly_the_floating_operands() {
    let mut vjp_cases = 0;
    for case in all_cases().iter().filter(|case| case.derivative_order == 1) {
        let (fixture, vjp) = named(&case.scenario).unwrap();
        let vjp = vjp.unwrap();
        for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
            let cotangent = [&vjp.first, &vjp.second][slot];
            assert_eq!(
                tensor.leaf_id().is_some(),
                cotangent.is_some(),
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

    assert_eq!(vjp_cases, EXPECTED_VJP_CASES);
}

/// Seeded VJP cases of the four operations: two seeds over each accepted fixture,
/// and a third, saturating seed over the overflow fixtures (two per operation: F16 and BF16).
const EXPECTED_VJP_CASES: usize = 2704;
