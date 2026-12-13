//! Mapped leaves retain the scalar tree and independent numeric checks.

use train_station::{NormOptions, ReduceOptions, VarOptions};

use super::super::enumerate_force_configs_with;
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::oracle::{OracleStatus, evaluate_forward, score_forward};
use crate::correctness::seed_families::MAPPED_REDUCTION_SCENARIOS;
use crate::correctness::{seed_cases_for, shipping_ledger};

const FAMILIES: &[&str] = &["var", "std", "norm", "product"];

#[test]
fn mapped_leaf_matrix_matches_ledger_and_rejects_forward_faults() {
    let ledger = shipping_ledger();

    for family in FAMILIES {
        let cases = seed_cases_for(family, false).expect("seed cases");
        let extra = match *family {
            "product" => Some("mapped_overflow"),
            "norm" => Some("mapped_p3"),
            _ => None,
        };

        for scenario in MAPPED_REDUCTION_SCENARIOS.iter().copied().chain(extra) {
            let case = cases
                .iter()
                .find(|case| case.scenario == scenario)
                .expect("mapped case");

            let row = ledger
                .rows()
                .iter()
                .find(|row| row.family() == *family && row.scenario() == scenario)
                .expect("mapped ledger row");

            assert_eq!(case.derivative_order, 0);
            assert_eq!(case.checks, row.checks());
        }

        let attributes = match *family {
            "var" | "std" => VarOptions::new([-1isize], false, 0).encode(),
            "norm" => NormOptions::new(2.0, Some(Box::new([-1])), false).encode(),
            _ => ReduceOptions::new([-1isize], false).encode(),
        };

        let values = if *family == "product" {
            vec![1.0; 65]
        } else {
            (0..65).map(|index| (index % 7) as f32 * 0.25).collect()
        };

        let inputs = [values];
        let shapes = [vec![65]];
        let oracle =
            evaluate_forward(family, &inputs, &shapes, &attributes).expect("independent oracle");

        let good = [oracle.values[0] as f32];
        let faulty = [good[0] + 1.0];

        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &good, None).status(),
            OracleStatus::Pass
        );
        assert_eq!(
            score_forward(family, &inputs, &shapes, &attributes, &faulty, None).status(),
            OracleStatus::Fail
        );
    }
}

#[test]
fn avx2_mapped_paths_require_the_registered_fma_capability() {
    let avx2_only = train_station::runtime::CpuFeatures::NONE.with_avx2(true);
    let avx2_fma = avx2_only.with_fma(true);

    for family in FAMILIES {
        let paths = crate::correctness::cases::registered_kernel_paths(family).expect("paths");
        let path = paths
            .iter()
            .find(|path| path.name.ends_with("avx2"))
            .expect("AVX2 path");

        assert!(!super::super::feature_available(path, &avx2_only));
        assert!(super::super::feature_available(path, &avx2_fma));
    }
}

#[test]
fn product_overflow_oracle_certifies_sign_and_rejects_finite_faults() {
    let attributes = ReduceOptions::new([-1isize], false).encode();

    for negative in [false, true] {
        let mut values = vec![4.0; 65];
        if negative {
            values[0] = -4.0;
        }

        let inputs = [values];
        let shapes = [vec![65]];

        let expected = if negative {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };

        for (candidate, status) in [
            (expected, OracleStatus::Pass),
            (-expected, OracleStatus::Fail),
            (f32::MAX, OracleStatus::Fail),
        ] {
            assert_eq!(
                score_forward("product", &inputs, &shapes, &attributes, &[candidate], None)
                    .status(),
                status
            );
        }
    }

    let mut scaled = vec![4.0; 65];
    scaled.extend_from_slice(&[0.25; 4]);
    let mut zero = vec![4.0; 65];
    zero.push(0.0);

    for values in [scaled, zero] {
        let shapes = [vec![values.len()]];
        assert_eq!(
            score_forward(
                "product",
                &[values],
                &shapes,
                &attributes,
                &[f32::INFINITY],
                None
            )
            .status(),
            OracleStatus::Fail
        );
    }
}

#[test]
fn mapped_leaf_boundaries_layouts_and_teams_are_bitwise_invariant() {
    let mut worker = open_worker();

    for family in FAMILIES {
        let cases = seed_cases_for(family, false).expect("seed cases");

        for case in cases
            .iter()
            .filter(|case| case.scenario.starts_with("mapped_"))
        {
            let configs = enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes)
                .expect("configs");

            for suffix in ["scalar", "sse", "avx2", "avx512"] {
                let name = format!("{family}_cpu_{suffix}");
                assert!(
                    configs.iter().any(|config| config.name == name),
                    "missing {name}: {configs:?}"
                );
            }

            #[cfg(feature = "parallel")]
            if case.scenario.starts_with("mapped_team_") {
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

    worker.shutdown().expect("shutdown");
}
