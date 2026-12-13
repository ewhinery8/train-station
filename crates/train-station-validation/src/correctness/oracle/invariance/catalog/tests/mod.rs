use super::force_configs;

#[test]
fn half_div_cases_require_configuration_invariance() {
    let mut checked = [0; 2];

    for case in crate::correctness::dtype_half::cases("div").unwrap() {
        if case.scenario.starts_with("half_f16_n") || case.scenario.starts_with("half_bf16_n") {
            assert!(
                case.checks
                    .contains(&crate::correctness::CheckKind::CanonicalInvariance)
            );
            checked[usize::from(case.derivative_order != 0)] += 1;
        }
    }

    assert!(checked.iter().all(|count| *count > 0));
}

#[test]
fn half_div_invariance_lists_packed_schedules_only_for_eligible_fixtures() {
    let host = train_station::runtime::CpuFeatures::detect();
    let mut checked = 0;

    for scenario in crate::correctness::dtype_half::scenarios("div")
        .into_iter()
        .filter(|scenario| scenario.name.contains("_n33_"))
    {
        let packed = !scenario.name.ends_with("broadcast");

        for (fixture, eligible) in [
            (scenario.fixture.clone(), packed),
            (scenario.fixture.with_reversed_last_axis(1), false),
        ] {
            let configurations = force_configs("div", 1, &fixture, &[]).unwrap();
            let contains = |kernel, schedule| {
                configurations.iter().any(|configuration| {
                    configuration.name == kernel
                        && configuration.configuration.as_deref() == Some(schedule)
                })
            };

            assert_eq!(
                contains("div_cpu_scalar", "half-packed-serial-scalar-cleanup"),
                eligible
            );

            if host.avx2() && host.fma() {
                assert_eq!(
                    contains("div_cpu_avx2", "half-packed-serial-masked-edge"),
                    eligible
                );
            }

            if !eligible {
                assert!(configurations.iter().all(|configuration| {
                    configuration
                        .configuration
                        .as_ref()
                        .is_none_or(|name| !name.starts_with("half-packed-"))
                }));
            }
            checked += 1;
        }
    }

    assert_eq!(checked, 8);
}
