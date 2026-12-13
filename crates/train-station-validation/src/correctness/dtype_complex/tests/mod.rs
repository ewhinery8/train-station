//! Reduction case/ledger completeness and concrete schedule discovery.

use super::{CheckKind, ObligationKind, ReferenceNote, cases, ledger_rows, scenarios};
use crate::correctness::oracle::enumerate_force_configs_with;

#[test]
fn complex_reduction_cases_require_both_oracles_and_invariance_for_both_widths() {
    let ledger = ledger_rows();
    let mut overflow_exceptions = 0;

    for family in ["product", "mean"] {
        let cases = cases(family).unwrap();
        assert_eq!(cases.len(), 132);

        for case in &cases {
            assert_eq!(case.contract.name(), family);
            assert!(!case.attributes.is_empty());
            assert!(case.checks.contains(&CheckKind::CanonicalInvariance));
            assert!(case.checks.contains(&if case.derivative_order == 0 {
                CheckKind::AccuracyOracle
            } else {
                CheckKind::GradientOracle
            }));

            let row = ledger
                .iter()
                .find(|row| row.id() == case.obligation_ids[0])
                .unwrap();

            let is_overflow_forward = family == "product"
                && case.derivative_order == 0
                && matches!(
                    case.scenario.as_str(),
                    "complex_c64_reduce_overflow" | "complex_c128_reduce_overflow"
                );

            if is_overflow_forward {
                assert_eq!(row.kind(), ObligationKind::WorkspaceDivergence);
                assert_eq!(row.reference(), ReferenceNote::Unavailable);
                assert_eq!(
                    case.checks,
                    [CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance]
                );
                overflow_exceptions += 1;
            } else {
                assert_eq!(row.kind(), ObligationKind::SupportedDomain);
                assert_eq!(row.reference(), ReferenceNote::Available);
                assert!(case.checks.contains(&if case.derivative_order == 0 {
                    CheckKind::ForwardValues
                } else {
                    CheckKind::Vjp
                }));
            }
        }
    }

    assert_eq!(overflow_exceptions, 2);
}

#[test]
fn complex_reduction_schedules_use_the_live_dtype_axes_and_worker_budget() {
    for family in ["product", "mean"] {
        let scenarios = scenarios(family);
        for narrow in [true, false] {
            for suffix in ["teams", "transposed", "empty_domain", "multi_axis"] {
                let scenario = scenarios
                    .iter()
                    .find(|scenario| scenario.narrow == narrow && scenario.name.ends_with(suffix))
                    .unwrap();

                for limit in [1, 4] {
                    let configs = enumerate_force_configs_with(
                        family,
                        limit,
                        &scenario.fixture,
                        &scenario.attributes,
                    )
                    .unwrap();
                    assert!(!configs.is_empty());
                    assert!(
                        configs.iter().all(|config| config.available
                            && config.name == format!("{family}_complex_cpu"))
                    );

                    let concrete: Vec<_> = configs
                        .iter()
                        .filter(|config| config.configuration.is_some())
                        .collect();
                    assert!(!concrete.is_empty(), "{}", scenario.name);
                    assert!(concrete.iter().any(|config| config.workers == Some(1)));

                    if limit == 4 && suffix == "teams" && cfg!(feature = "parallel") {
                        assert!(concrete.iter().any(|config| config.workers == Some(4)));
                    }
                }
            }
        }
    }
}
