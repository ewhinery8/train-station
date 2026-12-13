//! Source-wired oracle, fault and ISA/team obligations for the canonical row bodies.

use train_station::ops::AxisKeep;

use super::super::enumerate_force_configs_with;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::oracle::{OracleStatus, score_forward};
use crate::correctness::seed_families::SOFTMAX_ROW_SCENARIOS;
use crate::correctness::{seed_cases_for, shipping_ledger};

#[test]
fn row_cases_and_ledger_keep_the_same_accuracy_and_invariance_obligations() {
    let ledger = shipping_ledger();

    for family in ["softmax", "log_softmax", "logsumexp"] {
        let cases = seed_cases_for(family, false).unwrap();
        for scenario in SOFTMAX_ROW_SCENARIOS {
            let case = cases
                .iter()
                .find(|case| case.scenario == *scenario)
                .unwrap();
            let row = ledger
                .rows()
                .iter()
                .find(|row| row.family() == family && row.scenario() == *scenario)
                .unwrap();

            assert_eq!(case.derivative_order, 0);
            assert_eq!(case.checks, row.checks());
        }
    }
}

#[test]
fn independent_uniform_row_oracles_reject_wrong_normalizers() {
    let inputs = [vec![0.0; 65]];
    let shapes = [vec![65]];

    for family in ["softmax", "log_softmax", "logsumexp"] {
        let attributes = if family == "logsumexp" {
            AxisKeep::new(-1, false).encode().to_vec()
        } else {
            (-1i64).to_le_bytes().to_vec()
        };
        let expected = match family {
            "softmax" => vec![1.0 / 65.0; 65],
            "log_softmax" => vec![-65.0f32.ln(); 65],
            _ => vec![65.0f32.ln()],
        };

        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &expected, None).status(),
            OracleStatus::Pass
        );

        let mut faulty = expected;
        faulty[0] += 0.25;
        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &faulty, None).status(),
            OracleStatus::Fail
        );
    }
}

#[test]
fn canonical_rows_are_bitwise_invariant_across_isa_team_layout_and_tail() {
    let mut worker = open_worker();

    for family in ["softmax", "log_softmax", "logsumexp"] {
        for case in seed_cases_for(family, false)
            .unwrap()
            .iter()
            .filter(|case| SOFTMAX_ROW_SCENARIOS.contains(&case.scenario.as_str()))
        {
            let configs =
                enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes).unwrap();

            #[cfg(feature = "parallel")]
            if case.scenario == "row_team_rows" {
                for workers in [2, 4] {
                    assert!(
                        configs
                            .iter()
                            .any(|config| config.available && config.workers == Some(workers)),
                        "{family}: {configs:?}"
                    );
                }
            }

            assert!(
                configs
                    .iter()
                    .any(|config| config.available && config.configuration.is_some()),
                "{family}: {configs:?}"
            );

            let report = run_family_attrs(&mut worker, family, &case.fixture, &case.attributes);
            assert_eq!(
                report.status(),
                OracleStatus::Pass,
                "{family}/{}: {report:?}",
                case.scenario
            );
            assert_eq!(
                report.ineligible(),
                0,
                "{family}/{}: {report:?}",
                case.scenario
            );
        }
    }
}
