//! Projection enumeration must query half signatures and their private F32 panel schedules.

use crate::correctness::dtype_half;
use crate::correctness::oracle::enumerate_force_configs;

#[test]
fn half_projections_enumerate_their_actual_panel_schedules() {
    for family in ["bmm", "linear"] {
        for brain in [false, true] {
            let scenario = dtype_half::scenarios(family)
                .into_iter()
                .find(|scenario| scenario.brain == brain && scenario.name.ends_with("_tail"))
                .expect("half projection tail fixture");
            let configs = enumerate_force_configs(family, 4, &scenario.fixture).unwrap();

            let scheduled: Vec<_> = configs
                .iter()
                .filter_map(|config| config.configuration.as_deref())
                .collect();

            assert!(
                !scheduled.is_empty(),
                "{family} brain={brain}: missing concrete schedules"
            );
            assert!(
                scheduled.iter().all(|name| name.contains("half-f32-tile")),
                "{family} brain={brain}: {scheduled:?}"
            );
            assert!(configs.iter().any(|config| {
                config.available
                    && config.name.ends_with("_scalar")
                    && config.configuration.is_some()
            }));
        }
    }
}

#[test]
fn complex_matmul_lists_each_force_only_panel_schedule_at_the_actual_width() {
    use crate::correctness::dtype_complex;
    use crate::correctness::oracle::invariance::complex_matmul::schedules;

    for narrow in [true, false] {
        let scenario = dtype_complex::scenarios("matmul")
            .into_iter()
            .find(|scenario| scenario.narrow == narrow && scenario.name.ends_with("_8"))
            .expect("complex K=129 panel fixture");

        let limit = if cfg!(feature = "parallel") { 4 } else { 1 };
        let configs = enumerate_force_configs("matmul", limit, &scenario.fixture).unwrap();

        for suffix in ["cpu", "sse", "avx2"] {
            let path = format!("matmul_complex_packed_{suffix}");
            let listed = schedules(&path, &scenario.fixture, limit);

            assert_eq!(listed.len(), if limit == 4 { 3 } else { 1 });
            assert!(listed.iter().any(|(_, workers)| *workers == 1));

            let owned: Vec<_> = configs
                .iter()
                .filter(|config| config.name == path)
                .collect();
            assert!(!owned.is_empty(), "missing {path}");

            for config in owned {
                if config.available {
                    assert!(config.configuration.is_some());
                    assert!(listed.contains(&(
                        config.configuration.clone().unwrap(),
                        config.workers.unwrap(),
                    )));
                }
            }
        }

        assert!(
            configs
                .iter()
                .all(|config| config.name.starts_with("matmul_complex_"))
        );
    }
}
