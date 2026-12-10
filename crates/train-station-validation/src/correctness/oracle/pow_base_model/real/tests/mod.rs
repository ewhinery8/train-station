use super::real_pow_enclosure;

#[test]
fn exact_powers_and_special_classes() {
    for (base, exponent, expected) in [
        (2.0f64, 3.0, 8.0f64),
        (-2.0, 3.0, -8.0),
        (4.0, 0.5, 2.0),
        (0.0, 0.0, 1.0),
        (-0.0, -3.0, f64::NEG_INFINITY),
        (f64::from_bits(1), 1.0, f64::from_bits(1)),
    ] {
        let endpoints = real_pow_enclosure(base, exponent);
        assert_eq!(endpoints.map(f64::to_bits), [expected.to_bits(); 2]);
    }

    assert!(
        real_pow_enclosure(-2.0, 0.5)
            .iter()
            .all(|value| value.is_nan())
    );
}

#[test]
fn independent_enclosure_rejects_a_material_power_fault() {
    let endpoints = real_pow_enclosure(2.0, 0.5);

    assert!(
        endpoints
            .iter()
            .all(|value| (value - std::f64::consts::SQRT_2).abs() < 1e-15)
    );
    assert!(endpoints.iter().all(|value| (value - 1.5).abs() > 0.01));
}
