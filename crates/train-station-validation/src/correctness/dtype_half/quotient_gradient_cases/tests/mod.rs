//! One concrete obligation per div_trunc gradient fixture, seed and requested-input subset.

use std::collections::HashSet;

use super::{cases, demands, fixtures, has_vjps, ledger_rows, named};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote, seed_cases_for};

#[test]
fn div_trunc_gradient_cases_cover_every_dtype_seed_and_demand_once() {
    let rows = ledger_rows();
    let cases = cases();
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), EXPECTED_CASES);
    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), rows.len());
    let names: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(names.len(), cases.len());
    let mut per_dtype = [0usize; 4];
    for case in &cases {
        assert_eq!(case.family, "div_trunc");
        assert_eq!(case.path, "div_trunc_cpu_scalar");
        assert_eq!(case.contract.name(), "div_trunc");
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
        assert_eq!(case.fixture.bases(), fixture.fixture().bases());
        assert_eq!(
            (case.seed.is_some(), case.seed_wide.is_some()),
            (fixture.dtype() != "f64", fixture.dtype() == "f64")
        );
        let elements = vjp.seed.shape().iter().product::<u64>() as usize;
        assert_eq!(
            case.seed
                .as_ref()
                .map(Vec::len)
                .or(case.seed_wide.as_ref().map(Vec::len)),
            Some(elements)
        );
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
        let slot = ["f32", "f64", "f16", "bf16"]
            .iter()
            .position(|dtype| *dtype == fixture.dtype())
            .unwrap();
        per_dtype[slot] += 1;
    }
    assert!(per_dtype.iter().all(|&count| count > 0), "{per_dtype:?}");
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
fn div_trunc_gradient_scope_retains_the_empty_f64_wire_limit_and_wide_integer_rows() {
    let skipped: Vec<_> = fixtures()
        .iter()
        .filter(|fixture| !has_vjps(fixture))
        .map(|fixture| fixture.name())
        .collect();
    assert_eq!(skipped, EMPTY_F64);
    let independent = fixtures()
        .iter()
        .filter(|fixture| has_vjps(fixture) && fixture.native().is_none())
        .count();
    assert_eq!(independent, WIDE_INTEGER_ROWS);
    let masks: usize = fixtures()
        .iter()
        .map(|fixture| demands(fixture).count())
        .sum();
    assert!(masks > fixtures().len());
}

#[test]
fn div_trunc_gradient_cases_are_never_forced_to_a_kernel_path() {
    let cases = seed_cases_for("div_trunc", true).unwrap();
    let gradient: Vec<_> = cases
        .iter()
        .filter(|case| case.derivative_order == 1)
        .collect();
    assert_eq!(gradient.len(), EXPECTED_CASES);
    assert!(gradient.iter().all(|case| case.force_path.is_none()));
}

const EXPECTED_CASES: usize = 1710;
const EMPTY_F64: &[&str] = &["div_trunc_f64_ieee_tail0"];
const WIDE_INTEGER_ROWS: usize = 36;
