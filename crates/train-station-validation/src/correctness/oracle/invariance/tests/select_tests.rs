//! The selection kernels' own schedules are listed from their real layouts and
//! forced: serial, team of two and team of four must return identical bytes.

use super::super::enumerate_force_configs_with;
#[cfg(feature = "parallel")]
use crate::correctness::oracle::OracleStatus;
#[cfg(feature = "parallel")]
use crate::correctness::oracle::invariance::tests::force_work::{open_worker, run_family_attrs};
use crate::correctness::{SeedCase, seed_cases_for};

/// `(family, scenario)` whose fixture is large enough for every team. A build without
/// the `parallel` feature has no team to grant, so only the pooled build forces them.
#[cfg(feature = "parallel")]
const LARGE: [(&str, &str); 25] = [
    ("gather", "row_parallel"),
    ("gather", "row_parallel_mixed"),
    ("gather", "row_parallel_strided"),
    ("index_select", "row_parallel"),
    ("index_select", "row_parallel_strided"),
    ("masked_select", "multi_block"),
    ("masked_select", "multi_block_mixed"),
    ("masked_select", "multi_block_source_broadcast"),
    ("masked_select", "multi_block_strided"),
    ("masked_fill", "row_parallel"),
    ("masked_fill", "row_parallel_mixed"),
    ("masked_fill", "row_parallel_strided"),
    ("scatter", "row_parallel"),
    ("scatter", "row_parallel_dim0"),
    ("scatter", "row_parallel_mixed"),
    ("scatter", "row_parallel_strided"),
    ("scatter_add", "row_parallel"),
    ("scatter_add", "row_parallel_dim0"),
    ("scatter_add", "row_parallel_mixed"),
    ("scatter_add", "row_parallel_strided"),
    ("masked_scatter", "multi_block"),
    ("masked_scatter", "dense"),
    ("masked_scatter", "multi_block_mixed"),
    ("masked_scatter", "multi_block_strided"),
    ("masked_scatter", "sparse"),
];

fn forward_case(family: &str, scenario: &str) -> SeedCase {
    seed_cases_for(family, false)
        .expect("seed cases")
        .into_iter()
        .find(|case| case.scenario == scenario && case.derivative_order == 0)
        .unwrap_or_else(|| panic!("{family} has no {scenario} case"))
}

#[cfg(feature = "parallel")]
#[test]
fn large_selections_list_and_compare_every_team() {
    let mut worker = open_worker();
    for (family, scenario) in LARGE {
        let case = forward_case(family, scenario);
        let configs = enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes)
            .expect("configs");
        let listed = |name: &str| {
            configs
                .iter()
                .any(|config| config.configuration.as_deref() == Some(name))
        };
        assert!(
            listed("serial-scalar-cleanup")
                && listed("team2-scalar-cleanup")
                && listed("team4-scalar-cleanup"),
            "{family} {scenario}: {configs:?}"
        );
        let report = run_family_attrs(&mut worker, family, &case.fixture, &case.attributes);
        assert_eq!(report.status(), OracleStatus::Pass, "{family}: {report:?}");
        assert_eq!(report.ineligible(), 0, "{family}: {report:?}");
        assert_eq!(report.bitwise_mismatches(), 0, "{family}: {report:?}");
        for name in ["team2-scalar-cleanup", "team4-scalar-cleanup"] {
            assert!(
                report
                    .compared_configurations()
                    .iter()
                    .any(|label| label.contains(name)),
                "{family} did not compare {name}: {report:?}"
            );
        }
    }
}

#[test]
fn tiny_selections_do_not_request_teams() {
    for (family, scenario) in [
        ("gather", "dim0"),
        ("index_select", "dim0_rows"),
        ("masked_select", "contiguous"),
        ("masked_fill", "contiguous"),
        ("scatter", "dim0"),
        ("scatter_add", "dim0"),
        ("masked_scatter", "contiguous"),
    ] {
        let case = forward_case(family, scenario);
        let configs = enumerate_force_configs_with(family, 4, &case.fixture, &case.attributes)
            .expect("configs");
        assert!(
            configs.iter().all(|config| config
                .configuration
                .as_deref()
                .is_none_or(|name| !name.contains("team"))),
            "{family}: {configs:?}"
        );
        assert!(!configs.is_empty(), "{family} lists no kernel");
    }
}
