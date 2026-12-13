//! Independent expectations, planted faults and forced configurations for F32 lane reductions.

use train_station::ReduceOptions;

use super::super::enumerate_force_configs_with;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::oracle::{OracleStatus, evaluate_forward, score_forward};
use crate::correctness::seed_families::REDUCTION_LANE_SCENARIOS;
use crate::correctness::{seed_cases_for, shipping_ledger};

const FAMILIES: &[&str] = &["min", "max", "argmin", "argmax", "all", "any"];

#[test]
fn lane_matrix_and_ledger_require_the_same_oracle_and_invariance_checks() {
    let ledger = shipping_ledger();

    for family in FAMILIES {
        let cases = seed_cases_for(family, false).expect("seed cases");
        for scenario in REDUCTION_LANE_SCENARIOS {
            let case = cases
                .iter()
                .find(|case| case.scenario == *scenario)
                .expect("lane case");
            let row = ledger
                .rows()
                .iter()
                .find(|row| row.family() == *family && row.scenario() == *scenario)
                .expect("lane ledger row");
            assert_eq!(case.derivative_order, 0);
            assert_eq!(case.checks, row.checks());
        }
    }
}

#[test]
fn oracle_rejects_late_winners_wrong_zero_signs_and_wrong_truth_bytes() {
    let attributes = ReduceOptions::new([-1isize], false).encode();

    for (family, winner) in [
        ("min", -2.0),
        ("max", 2.0),
        ("argmin", -2.0),
        ("argmax", 2.0),
    ] {
        let mut values = vec![1.0f32; 33];
        values[7] = winner;
        values[8] = winner;

        let inputs = [values];
        let shapes = [vec![33]];
        let oracle = evaluate_forward(family, &inputs, &shapes, &attributes).expect("oracle");

        if family.starts_with("arg") {
            assert_eq!(oracle.bool_bytes, Some(7i64.to_le_bytes().to_vec()));
            let good = 7i64.to_le_bytes();
            let faulty = 8i64.to_le_bytes();
            assert_eq!(
                score_forward(family, &inputs, &shapes, &attributes, &[], Some(&good)).status(),
                OracleStatus::Pass
            );
            assert_eq!(
                score_forward(family, &inputs, &shapes, &attributes, &[], Some(&faulty)).status(),
                OracleStatus::Fail
            );
        } else {
            assert_eq!(oracle.values, [f64::from(winner)]);
            assert_eq!(
                score_forward(family, &inputs, &shapes, &attributes, &[winner], None).status(),
                OracleStatus::Pass
            );
            assert_eq!(
                score_forward(family, &inputs, &shapes, &attributes, &[1.0], None).status(),
                OracleStatus::Fail
            );
            let zeros = [vec![-0.0f32, 0.0]];
            assert_eq!(
                score_forward(family, &zeros, &[vec![2]], &attributes, &[-0.0], None).status(),
                OracleStatus::Pass
            );
            assert_eq!(
                score_forward(family, &zeros, &[vec![2]], &attributes, &[0.0], None).status(),
                OracleStatus::Fail
            );
        }
    }

    for (family, expected) in [("all", 0u8), ("any", 1u8)] {
        let inputs = [vec![-0.0f32, f32::NAN, f32::from_bits(1)]];
        assert_eq!(
            score_forward(
                family,
                &inputs,
                &[vec![3]],
                &attributes,
                &[],
                Some(&[expected])
            )
            .status(),
            OracleStatus::Pass
        );
        assert_eq!(
            score_forward(
                family,
                &inputs,
                &[vec![3]],
                &attributes,
                &[],
                Some(&[1 - expected])
            )
            .status(),
            OracleStatus::Fail
        );
    }
}

#[test]
fn lane_boundaries_offsets_and_independent_rows_are_bitwise_invariant() {
    let mut worker = open_worker();

    for family in FAMILIES {
        let cases = seed_cases_for(family, false).expect("seed cases");

        for case in cases.iter().filter(|case| {
            REDUCTION_LANE_SCENARIOS.contains(&case.scenario.as_str())
                || case.scenario.starts_with("bool_lane_")
        }) {
            let configs = enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes)
                .expect("configs");

            #[cfg(feature = "parallel")]
            if case.scenario.starts_with("lane_team_") {
                for workers in [2, 4] {
                    assert!(
                        configs
                            .iter()
                            .any(|config| config.available && config.workers == Some(workers)),
                        "{family}/{} omitted team{workers}: {configs:?}",
                        case.scenario
                    );
                }
            }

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
            assert_eq!(
                report.bitwise_mismatches(),
                0,
                "{family}/{}: {report:?}",
                case.scenario
            );
            assert!(report.configs_compared() > 0);

            for config in configs.iter().filter(|config| config.available) {
                if let Some(name) = &config.configuration {
                    assert!(
                        report
                            .compared_configurations()
                            .iter()
                            .any(|label| label.contains(name)),
                        "{family}/{} omitted {name}: {report:?}",
                        case.scenario
                    );
                }
            }
        }
    }
}
