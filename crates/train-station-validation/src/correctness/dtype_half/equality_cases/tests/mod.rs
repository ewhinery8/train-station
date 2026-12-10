//! The case and ledger set covers every fixture once and its checker rejects planted faults.

use std::collections::HashSet;

use super::{Comparison, cases, ledger_rows, named};
use crate::correctness::{
    CheckKind, CheckStatus, ComparisonPolicy, ObligationKind, compare_values,
};
use crate::worker::EncodedTensor;

#[test]
fn half_equality_cases_discharge_one_obligation_per_fixture() {
    let rows = ledger_rows();

    // `eq` and `ne` have the 280 fixtures; `lt`, `le`, `gt` and `ge` add their 36 operand-order cells.
    assert_eq!(rows.len(), 1824);

    let row_ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(row_ids.len(), 1824);

    for (comparison, operation, count) in [
        (Comparison::Eq, "eq", 280),
        (Comparison::Ne, "ne", 280),
        (Comparison::Lt, "lt", 316),
        (Comparison::Le, "le", 316),
        (Comparison::Gt, "gt", 316),
        (Comparison::Ge, "ge", 316),
    ] {
        let cases = cases(comparison);
        assert_eq!(cases.len(), count);
        for case in &cases {
            assert_eq!(case.family, operation);
            assert_eq!(case.path, format!("{operation}_cpu_scalar"));
            assert_eq!(case.contract.name(), operation);
            assert!(case.case_id.starts_with(&format!("{operation}-")));
        }
    }

    for case in all_cases() {
        assert!(!case.gap && case.force_path.is_none());
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character)),
            "{} must be a safe artifact name",
            case.case_id
        );
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(
            row_ids.contains(case.obligation_ids[0].as_str()),
            "{}",
            case.case_id
        );
    }

    let count = |kind: ObligationKind, dtype: &str| {
        rows.iter()
            .filter(|row| row.kind() == kind && row.dtype() == dtype)
            .count()
    };
    for dtype in ["f16", "bf16"] {
        assert!(count(ObligationKind::SupportedDomain, dtype) > 0);
        assert!(count(ObligationKind::WorkspaceDivergence, dtype) > 0);
    }

    assert_eq!(
        rows.iter()
            .filter(|row| row.kind() == ObligationKind::SupportedDomain)
            .count()
            + rows
                .iter()
                .filter(|row| row.kind() == ObligationKind::WorkspaceDivergence)
                .count(),
        1824
    );
}

fn all_cases() -> Vec<crate::correctness::cases::SeedCase> {
    [
        Comparison::Eq,
        Comparison::Ne,
        Comparison::Lt,
        Comparison::Le,
        Comparison::Gt,
        Comparison::Ge,
    ]
    .into_iter()
    .flat_map(cases)
    .collect()
}

#[test]
fn half_equality_checks_follow_the_native_classification() {
    for case in all_cases() {
        let fixture = named(&case.scenario).unwrap();
        let expected: &[CheckKind] = match &fixture.native {
            Some(native) if native.bytes() == fixture.accepted().bytes() => &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ],
            Some(_) => &[CheckKind::ForwardStructure, CheckKind::AccuracyOracle],
            None => &[CheckKind::AccuracyOracle],
        };
        assert_eq!(case.checks, expected, "{}", case.case_id);
    }

    // Wide integers have no pinned native result, so each comparison has the same 36
    // independent-only fixtures. Since the single-round switch the half comparison is judged
    // against the
    // single-round half result, so every native-carried fixture is parity except the BF16
    // I64/U64 exact integer midpoint, where LibTorch's F32 staging rounds twice: `eq`, `ne`,
    // `lt` and `ge` have those two divergent fixtures (242/2/36), `le` and `gt` agree (244/0/36).
    for (comparison, expected) in [
        (Comparison::Eq, (242, 2, 36)),
        (Comparison::Ne, (242, 2, 36)),
        (Comparison::Lt, (242, 2, 36)),
        (Comparison::Le, (244, 0, 36)),
        (Comparison::Gt, (244, 0, 36)),
        (Comparison::Ge, (242, 2, 36)),
    ] {
        assert_eq!(split(comparison, false), expected, "{comparison:?}");

        for case in cases(comparison) {
            if case.checks.len() == 2 {
                assert!(
                    case.scenario.ends_with("_i64_bf16_exact_integer_midpoint")
                        || case.scenario.ends_with("_u64_bf16_exact_integer_midpoint"),
                    "{}",
                    case.case_id
                );
            }
        }
    }

    // The 36 `lt` operand-order cells keep identical native and accepted bytes, so none diverges:
    // the 8 I128/U128 cells are independent-only and the other 28 are native parity.
    assert_eq!(split(Comparison::Lt, true), (28, 0, 8));
    assert_eq!(split(Comparison::Le, true), (28, 0, 8));
    assert_eq!(split(Comparison::Gt, true), (28, 0, 8));
    assert_eq!(split(Comparison::Ge, true), (28, 0, 8));
}

/// Native-parity, native-divergent and independent-only case counts, with or without the
/// operand-order cells.
fn split(comparison: Comparison, order_cells: bool) -> (usize, usize, usize) {
    let (mut parity, mut divergent, mut independent) = (0, 0, 0);
    for case in cases(comparison) {
        if case.scenario.contains("_order_") != order_cells {
            continue;
        }
        match case.checks.len() {
            3 => parity += 1,
            2 => divergent += 1,
            _ => independent += 1,
        }
    }
    (parity, divergent, independent)
}

#[test]
fn half_equality_exact_gate_rejects_value_shape_and_arity_faults() {
    let mut faults = 0;
    for case in all_cases() {
        let expected = named(&case.scenario).unwrap().accepted();
        let exact = compare_values(
            std::slice::from_ref(expected),
            std::slice::from_ref(expected),
            ComparisonPolicy::BOOL,
        );
        assert_eq!(exact.status(), CheckStatus::Pass, "{}", case.case_id);

        if !expected.bytes().is_empty() {
            let mut bytes = expected.bytes().to_vec();
            bytes[0] ^= 1;
            let flipped = EncodedTensor::new(expected.shape().to_vec(), bytes);
            let score = compare_values(
                &[flipped],
                std::slice::from_ref(expected),
                ComparisonPolicy::BOOL,
            );
            assert_eq!(score.status(), CheckStatus::Fail, "{}", case.case_id);
            faults += 1;
        }

        let mut shape = expected.shape().to_vec();
        shape.push(1);
        let reshaped = EncodedTensor::new(shape, expected.bytes().to_vec());
        let score = compare_values(
            &[reshaped],
            std::slice::from_ref(expected),
            ComparisonPolicy::BOOL,
        );
        assert_eq!(score.status(), CheckStatus::Fail, "{}", case.case_id);

        let score = compare_values(&[], std::slice::from_ref(expected), ComparisonPolicy::BOOL);
        assert_eq!(score.status(), CheckStatus::Fail, "{}", case.case_id);
        faults += 2;
    }
    assert!(faults > 1600);
}

#[test]
fn half_equality_forces_only_pairs_the_f32_family_serves() {
    let (forced, excluded): (Vec<_>, Vec<_>) =
        all_cases().into_iter().partition(super::forces_path);
    assert!(!excluded.is_empty());
    assert_eq!(forced.len() + excluded.len(), 1824);

    for operation in ["eq", "ne", "lt", "le", "gt", "ge"] {
        assert!(excluded.iter().any(|case| case.family == operation));
        assert!(forced.iter().any(|case| case.family == operation));
    }

    for case in &excluded {
        assert_eq!(
            named(&case.scenario).unwrap().common,
            "f64",
            "{}",
            case.case_id
        );
    }

    for case in &forced {
        assert_ne!(
            named(&case.scenario).unwrap().common,
            "f64",
            "{}",
            case.case_id
        );
    }
}
