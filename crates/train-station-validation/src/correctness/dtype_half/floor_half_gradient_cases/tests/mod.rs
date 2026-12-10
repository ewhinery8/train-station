//! One concrete obligation per half `div_floor` gradient fixture, seed and requested-input
//! subset.

use std::collections::HashSet;

use super::{cases, demands, fixtures, ledger_rows, named};
use crate::correctness::{CheckKind, ObligationKind, ReferenceNote};

#[test]
fn half_div_floor_gradient_cases_cover_every_dtype_seed_and_demand_once() {
    let rows = ledger_rows();
    let cases = cases();
    assert_eq!(rows.len(), cases.len());
    assert_eq!(cases.len(), EXPECTED_CASES);
    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), rows.len());
    let names: HashSet<_> = cases.iter().map(|case| &case.case_id).collect();
    assert_eq!(names.len(), cases.len());

    let mut per_dtype = [0usize; 2];
    for case in &cases {
        assert_eq!(
            (case.family.as_str(), case.derivative_order),
            ("div_floor", 1)
        );
        assert_eq!(case.path, "div_floor_cpu_scalar");
        assert_eq!(case.contract.name(), "div_floor");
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
            (true, false)
        );

        let elements = vjp.seed.shape().iter().product::<u64>() as usize;
        assert_eq!(case.seed.as_ref().map(Vec::len), Some(elements));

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
        per_dtype[usize::from(fixture.dtype() == "bf16")] += 1;
    }

    assert!(per_dtype.iter().all(|&count| count > 0), "{per_dtype:?}");
    assert_eq!(fixtures().len(), 348);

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

    assert!(
        fixtures()
            .iter()
            .all(|fixture| demands(fixture).count() > 0)
    );
}

const EXPECTED_CASES: usize = 1224;
