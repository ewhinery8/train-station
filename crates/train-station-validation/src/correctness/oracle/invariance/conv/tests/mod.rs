#[test]
fn convolution_sweep_names_concrete_schedules_including_tiny_packed_paths() {
    let cases = crate::correctness::conv::cases("conv1d").unwrap();
    let configs = crate::correctness::oracle::invariance::catalog::force_configs(
        "conv1d",
        4,
        &cases[0].fixture,
        &cases[0].attributes,
    )
    .unwrap();

    assert!(
        configs
            .iter()
            .filter(|config| config.available)
            .all(|config| config.configuration.is_some())
    );
    assert!(
        configs
            .iter()
            .any(|config| config.configuration.as_deref() == Some("conv-serial-scalar"))
    );

    if train_station::runtime::CpuFeatures::detect().avx2()
        && train_station::runtime::CpuFeatures::detect().fma()
    {
        assert!(
            configs
                .iter()
                .any(|config| config.configuration.as_deref() == Some("conv-serial-avx2-k64"))
        );
    }

    let adjoints = super::adjoints(&configs);
    assert_eq!(configs.len(), adjoints.len());
    assert!(
        adjoints
            .iter()
            .all(|config| config.name.contains("_adjoint_cpu_"))
    );

    for (forward, adjoint) in configs.iter().zip(&adjoints) {
        assert_eq!(forward.configuration, adjoint.configuration);
        assert_eq!(forward.workers, adjoint.workers);
    }
}

#[test]
fn typed_convolution_sweep_names_wide_forward_and_adjoint_schedules() {
    for family in ["conv1d", "conv2d"] {
        let cases = crate::correctness::conv::cases(family).unwrap();

        for dtype in ["f64", "f16", "bf16"] {
            let case = cases
                .iter()
                .find(|case| {
                    crate::correctness::conv::dtype(case) == dtype
                        && case.scenario.ends_with("_grouped_bias")
                })
                .unwrap();
            let configs = crate::correctness::oracle::invariance::catalog::force_configs(
                family,
                4,
                &case.fixture,
                &case.attributes,
            )
            .unwrap();

            for depth in [32, 64] {
                let name = format!("conv-serial-wide-k{depth}");
                assert!(configs.iter().any(|config| {
                    config.available && config.configuration.as_deref() == Some(name.as_str())
                }));
            }

            let adjoints = super::adjoints(&configs);
            assert_eq!(configs.len(), adjoints.len());

            for (forward, adjoint) in configs.iter().zip(&adjoints) {
                assert!(adjoint.name.contains("_adjoint_cpu_"));
                assert_eq!(forward.configuration, adjoint.configuration);
                assert_eq!(forward.workers, adjoint.workers);
            }
        }
    }
}
