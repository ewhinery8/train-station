//! Independent scan expectations, fault sensitivity and concrete row-lane schedules.

use std::io::Write;

use super::super::enumerate_force_configs_with;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::oracle::{OracleStatus, evaluate_forward, score_forward};
use crate::correctness::seed_families::{SCAN_LANE_SCENARIOS, SCAN_VJP_SCENARIOS};
use crate::correctness::{seed_cases_for, shipping_ledger};
use crate::worker::{CaseRequest, IsolatedWorker, WorkerOutcome};

#[test]
fn scan_cases_and_ledger_keep_the_oracle_and_invariance_obligations() {
    let ledger = shipping_ledger();

    for family in ["cumsum", "cumprod"] {
        let cases = seed_cases_for(family, false).expect("scan cases");

        for (scenarios, order) in [(SCAN_LANE_SCENARIOS, 0), (SCAN_VJP_SCENARIOS, 1)] {
            for scenario in scenarios {
                let case = cases
                    .iter()
                    .find(|case| case.scenario == *scenario && case.derivative_order == order)
                    .expect("scan fixture");
                let row = ledger
                    .rows()
                    .iter()
                    .find(|row| row.family() == family && row.scenario() == *scenario)
                    .expect("scan ledger row");

                assert_eq!(case.checks, row.checks(), "{family}/{scenario}");
                assert!(
                    case.checks
                        .contains(&crate::correctness::CheckKind::CanonicalInvariance)
                );

                let oracle = if order == 0 {
                    crate::correctness::CheckKind::AccuracyOracle
                } else {
                    crate::correctness::CheckKind::GradientOracle
                };
                assert!(case.checks.contains(&oracle), "{family}/{scenario}");
            }
        }
    }
}

#[test]
fn scan_row_boundaries_layouts_and_worker_tails_compare_every_concrete_schedule() {
    let mut worker = open_worker();

    for family in ["cumsum", "cumprod"] {
        let cases = seed_cases_for(family, false).expect("scan cases");

        for case in cases
            .iter()
            .filter(|case| SCAN_LANE_SCENARIOS.contains(&case.scenario.as_str()))
        {
            let configs = enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes)
                .expect("scan configurations");

            for path in configs
                .iter()
                .filter(|config| config.available && config.configuration.is_none())
            {
                assert!(
                    configs.iter().any(|config| {
                        config.name == path.name && config.configuration.is_some()
                    }),
                    "{} omitted concrete schedules",
                    path.name
                );
            }

            #[cfg(feature = "parallel")]
            if case.scenario.starts_with("scan_team_") {
                for workers in [2, 4] {
                    assert!(
                        configs
                            .iter()
                            .any(|config| { config.available && config.workers == Some(workers) }),
                        "{family}/{} omitted team{workers}: {configs:?}",
                        case.scenario
                    );
                }
            }

            let report = run_family_attrs(&mut worker, family, &case.fixture, &case.attributes);

            if report.status() != OracleStatus::Pass {
                trace_scan_paths(&mut worker, case);
            }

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

fn trace_scan_paths(worker: &mut IsolatedWorker, case: &crate::correctness::SeedCase) {
    let request = CaseRequest::new(
        &case.case_id,
        (case.contract.name(), case.contract.semantic_version()),
        (case.attributes.clone(), case.fixture.encode().unwrap()),
    );

    let configs =
        enumerate_force_configs_with(&case.family, 4, &case.fixture, &case.attributes).unwrap();
    let mut requests = vec![("automatic".to_string(), request.clone())];
    for config in configs.into_iter().filter(|config| config.available) {
        let forced = if let Some(name) = &config.configuration {
            request.clone().with_force_schedule(
                (&config.name, &config.version),
                (name, config.workers.unwrap_or(1)),
            )
        } else {
            request
                .clone()
                .with_force_path(&config.name, &config.version)
        };
        requests.push((format!("{config:?}"), forced));
    }

    for (label, request) in requests {
        let (outputs, paths) = match worker.execute(&request).unwrap() {
            WorkerOutcome::Checked { outputs, paths, .. } => (outputs, paths),
            WorkerOutcome::Outputs(outputs) => (outputs, Vec::new()),
            outcome => {
                writeln!(
                    std::io::stderr().lock(),
                    "{} {label}: {outcome:?}",
                    case.case_id
                )
                .expect("write scan diagnostic");
                continue;
            }
        };

        for output in outputs {
            let words: Vec<_> = output
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .take(128)
                .map(|word| u32::from_le_bytes(*word))
                .collect();

            writeln!(
                std::io::stderr().lock(),
                "{} {label} selected={paths:?} shape={:?} bytes={} first128words={words:08x?}",
                case.case_id,
                output.shape(),
                output.bytes().len()
            )
            .expect("write scan diagnostic");
        }
    }
}

#[test]
fn scan_oracle_classifies_each_publication_without_narrowing_the_carry() {
    let inf = f32::INFINITY;

    for (family, lane, expected) in [
        ("cumsum", vec![3e38, 3e38, -3e38], vec![3e38, inf, 3e38]),
        (
            "cumsum",
            vec![1e8, 1.0, -1e8, 2.0],
            vec![1e8, 1e8, 1.0, 3.0],
        ),
        (
            "cumsum",
            vec![1.0, inf, -inf, 2.0],
            vec![1.0, inf, f32::NAN, f32::NAN],
        ),
        ("cumprod", vec![-0.0, -2.0, 0.5], vec![-0.0, 0.0, 0.0]),
        ("cumprod", vec![2.0, 0.0, inf], vec![2.0, 0.0, f32::NAN]),
    ] {
        // Seventeen independent rows include full 2/4/8-lane groups and a scalar tail.
        let inputs = [lane.repeat(17)];
        let shapes = [vec![17, lane.len()]];
        let attributes = (-1i64).to_le_bytes();
        let oracle = evaluate_forward(family, &inputs, &shapes, &attributes).expect("scan oracle");
        let expected = expected.repeat(17);

        for (actual, expected) in oracle.values.iter().zip(&expected) {
            let actual = *actual as f32;
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }

        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &expected, None).status(),
            OracleStatus::Pass
        );

        let mut fault = expected;
        fault[0] = f32::NAN;
        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &fault, None).status(),
            OracleStatus::Fail
        );
    }

    let inputs = [[-0.0f32, -2.0, 0.5].repeat(17)];
    let fault = vec![0.0f32; 51];

    assert_eq!(
        score_forward(
            "cumprod",
            &inputs,
            &[vec![17, 3]],
            &(-1i64).to_le_bytes(),
            &fault,
            None
        )
        .status(),
        OracleStatus::Fail
    );
}
