#[test]
fn broadcast_copy_forces_strided_conversion_and_only_eligible_simd_pairs() {
    let scenarios = crate::correctness::cases::copy_public::scenarios();
    let broadcast = scenarios
        .iter()
        .find(|scenario| {
            scenario.source == "i32" && scenario.target == "f32" && scenario.layout == "broadcast"
        })
        .unwrap();

    let configs = super::force_configs(broadcast);
    assert!(configs.iter().any(|config| config.name == "cast_cpu_sse"));
    assert!(configs.iter().any(|config| config.name == "cast_cpu_avx2"));
    assert!(
        configs
            .iter()
            .filter_map(|config| config.configuration.as_deref())
            .all(|schedule| schedule == "strided-direct-serial")
    );
    let direct_half = scenarios
        .iter()
        .find(|scenario| scenario.source == "f64" && scenario.target == "f16")
        .unwrap();
    assert!(
        super::force_configs(direct_half)
            .iter()
            .all(|config| config.name == "cast_cpu_portable")
    );
}
