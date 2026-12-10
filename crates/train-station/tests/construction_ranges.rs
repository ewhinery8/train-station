//! Exact typed construction ranges and endpoint rounding.
use train_station::{Arange, Tensor, TensorOptions};
#[test]
fn exact_wide_integer_ranges_and_output_rounding() {
    let signed = Tensor::arange(Arange::new(i128::MIN, i128::MAX, i128::MAX)).unwrap();
    assert_eq!(
        signed.to_vec::<i128>().unwrap(),
        [i128::MIN, -1, i128::MAX - 1]
    );
    assert_eq!(
        Tensor::arange(Arange::new(i128::MAX, i128::MIN, i128::MIN))
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [i128::MAX, -1]
    );
    assert_eq!(
        Tensor::arange(Arange::new(u128::MAX - 9, u128::MAX, 4))
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [u128::MAX - 9, u128::MAX - 5, u128::MAX - 1]
    );
    assert!(Tensor::arange(Arange::new(0u128, u128::MAX, 1)).is_err());
    assert_eq!(Tensor::arange(Arange::new(9u64, 1, 2)).unwrap().numel(), 0);

    for spec in [
        Arange::new(0.0, 1.0, 0.0),
        Arange::new(0.0, 1.0, f32::INFINITY),
        Arange::new(f32::NAN, 1.0, 1.0),
    ] {
        assert!(Tensor::arange(spec).is_err());
    }

    let values = Tensor::arange_with(
        Arange::new(16777216i64, 16777220, 1),
        TensorOptions::default(),
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    assert_eq!(values, [16777216.0, 16777216.0, 16777218.0, 16777220.0]);
    assert!(
        Tensor::arange_with(
            Arange::new(126i64, 130, 1),
            TensorOptions::new(&train_station::I8_DTYPE)
        )
        .is_err()
    );
    assert_eq!(
        Tensor::arange(Arange::new(-0.0f32, 1.0, 0.25))
            .unwrap()
            .shape(),
        [4]
    );
    assert_eq!(
        Tensor::arange(Arange::new(-f64::MAX, f64::MAX, f64::MAX))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [-f64::MAX, 0.0]
    );

    let step = f64::MAX * 0.75;
    // `2*step` alone overflows, while the in-range third value is finite. Sterbenz
    // subtraction and exact doubling derive this expected value without fused arithmetic.
    assert_eq!(
        Tensor::arange(Arange::new(-f64::MAX, f64::MAX, step))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [-f64::MAX, step - f64::MAX, 2.0 * (step - f64::MAX * 0.5)]
    );

    for sign in [1.0f64, -1.0] {
        let values = Tensor::arange(Arange::new(
            0.0 * sign,
            f64::from_bits(1) * sign,
            f64::MAX * sign,
        ))
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].to_bits(), (0.0 * sign).to_bits());
    }

    let midpoint = 1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-30);
    assert_eq!(
        Tensor::arange_with(
            Arange::new(midpoint, midpoint + 0.1, 1.0),
            TensorOptions::new(&train_station::F16_DTYPE)
        )
        .unwrap()
        .to_vec::<train_station::F16>()
        .unwrap()[0]
            .to_bits(),
        0x3c01
    );

    let midpoint = (1i128 << 100) + (1i128 << 92) + 1;
    assert_eq!(
        Tensor::arange_with(
            Arange::new(midpoint, midpoint + 1, 1),
            TensorOptions::new(&train_station::BF16_DTYPE)
        )
        .unwrap()
        .to_vec::<train_station::Bf16>()
        .unwrap()[0]
            .to_bits(),
        0x7181
    );

    assert_eq!(
        Tensor::linspace(-0.0, 1.0, 1)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(Tensor::linspace(-1.0, 1.0, 0).unwrap().numel(), 0);
    assert_eq!(
        Tensor::linspace(-f32::MAX, f32::MAX, 3)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [-f32::MAX, 0.0, f32::MAX]
    );
    assert!(Tensor::linspace(f32::NAN, 1.0, 0).is_err());
}
