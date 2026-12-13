//! One concrete obligation per fixture/seed/demand, correct F32/F64 forced lanes and wire scope.

use std::collections::HashSet;

use super::{cases, fixtures, has_vjps, ledger_rows, named, result_dtype};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote, seed_cases_for};

#[test]
fn div_floor_cases_cover_every_native_forward_seed_and_demand_once() {
    let rows = ledger_rows();
    let cases = cases();

    assert_eq!(cases.len(), 622);
    assert_eq!(rows.len(), cases.len());
    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), rows.len());
    let names: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(names.len(), cases.len());

    for case in cases {
        assert_eq!(case.family, "div_floor");
        assert_eq!(case.path, "div_floor_cpu_scalar");
        assert_eq!(case.contract.name(), "div_floor");
        // The contract names every numeric dtype (integers since d05c, halves since d06i); the
        // fixtures are F32/F64.
        assert_eq!(
            case.contract.dtype_names(),
            [
                "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128",
                "u128", "f16", "bf16"
            ]
        );
        assert!(!case.gap && case.force_path.is_none());
        assert_eq!(case.obligation_ids.len(), 1);
        assert!(ids.contains(case.obligation_ids[0].as_str()));
        assert!(
            case.case_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "_-".contains(character))
        );

        let (fixture, vjp) = named(&case.scenario).unwrap();
        let dtype = result_dtype(&case).unwrap();
        assert_eq!(dtype, fixture.dtype);
        assert_eq!(
            (case.seed.is_some(), case.seed_wide.is_some()),
            (
                vjp.is_some() && dtype == "f32",
                vjp.is_some() && dtype == "f64"
            )
        );

        let wanted: &[CheckKind] = if let Some(vjp) = vjp {
            let demand = case
                .scenario
                .rsplit_once("__demand_")
                .unwrap()
                .1
                .parse::<u8>()
                .unwrap();

            for (slot, tensor) in case.fixture.tensors().iter().enumerate() {
                assert_eq!(tensor.leaf_id().is_some(), demand & (1 << slot) != 0);
            }
            assert_eq!(case.fixture.bases(), fixture.fixture.bases());

            let seed: Vec<u8> = if let Some(seed) = &case.seed {
                seed.iter().flat_map(|value| value.to_le_bytes()).collect()
            } else {
                case.seed_wide
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect()
            };
            assert_eq!(seed, vjp.seed.bytes());

            &[
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
            ]
        } else {
            &[
                CheckKind::ForwardStructure,
                CheckKind::ForwardValues,
                CheckKind::AccuracyOracle,
            ]
        };
        assert_eq!(case.checks, wanted);
    }

    assert!(
        rows.iter()
            .all(|row| row.kind() == ObligationKind::SupportedDomain
                && row.reference() == ReferenceNote::Available)
    );
}

#[test]
fn div_floor_seed_scope_retains_the_empty_f64_wire_limit() {
    let skipped: Vec<_> = fixtures()
        .iter()
        .filter(|fixture| !fixture.vjps.is_empty() && !has_vjps(fixture))
        .map(|fixture| fixture.name.as_str())
        .collect();
    assert_eq!(skipped, ["div_floor_f64_ieee_tail0"]);
    assert_eq!(
        fixtures()
            .iter()
            .filter(|fixture| fixture.wide_quotient)
            .count(),
        16
    );
}

#[test]
fn div_floor_forces_forward_on_the_result_dtype_kernel_only() {
    let all = seed_cases_for("div_floor", true).unwrap();
    // The half and mixed-pair fixtures have their own forced-path controls (d06i).
    let cases: Vec<_> = all
        .iter()
        .filter(|case| !case.scenario.starts_with("half_div_floor_"))
        .collect();
    let forced: Vec<_> = cases
        .iter()
        .copied()
        .filter(|case| case.force_path.is_some())
        .collect();
    assert_eq!(forced.len(), 400);

    for case in forced {
        assert_eq!(case.derivative_order, 0);
        let dtype = result_dtype(case).unwrap();
        assert_eq!(
            case.force_path.as_ref().unwrap().0.contains("_f64_"),
            dtype == "f64"
        );
        assert!(case.checks.contains(&CheckKind::Dispatch));
    }

    assert_eq!(cases.len(), 1022);
}
