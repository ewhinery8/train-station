//! Legacy Bool/I64 classification must force the signature it actually executes.
use crate::correctness::oracle::OracleStatus;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::seed_cases_for;

#[test]
fn legacy_integer_classification_forces_declared_schedules() {
    let mut worker = open_worker();
    for family in ["isfinite", "isnan", "isinf"] {
        for scenario in ["bool", "i64"] {
            let case = seed_cases_for(family, false)
                .unwrap()
                .into_iter()
                .find(|case| case.scenario == scenario && case.derivative_order == 0)
                .unwrap();
            let report = run_family_attrs(&mut worker, family, &case.fixture, &case.attributes);
            assert_eq!(
                report.status(),
                OracleStatus::Pass,
                "{family} {scenario}: {report:?}"
            );
            assert_eq!(report.bitwise_mismatches(), 0);
            assert_eq!(report.ineligible(), 0);
            assert!(
                report
                    .compared_configurations()
                    .iter()
                    .all(|label| !label.contains("vector"))
            );
        }
    }
}
