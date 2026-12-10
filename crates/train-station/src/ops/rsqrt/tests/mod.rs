use crate::{BackwardOptions, Tensor};

#[test]
fn input_gradient_preserves_signed_zero_nonfinite_and_extent_limits() {
    for (seed, expected) in [
        (0.0f32, Some((-0.0f32).to_bits())),
        (-0.0, Some(0.0f32.to_bits())),
        (f32::INFINITY, Some(f32::NEG_INFINITY.to_bits())),
        (f32::NEG_INFINITY, Some(f32::INFINITY.to_bits())),
        (f32::NAN, None),
    ] {
        let input = Tensor::scalar(4.0f32).unwrap().requires_grad(true).unwrap();
        input
            .rsqrt()
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(seed).unwrap()),
                ..Default::default()
            })
            .unwrap();

        let actual = input.grad().unwrap().to_vec::<f32>().unwrap()[0];
        if let Some(bits) = expected {
            assert_eq!(actual.to_bits(), bits);
        } else {
            assert!(actual.is_nan());
        }
    }

    // The derivative at a zero input follows the sign of the zero (ATen composes
    // `-0.5 * g * rsqrt(x)^3` and `rsqrt(-0)` is `-inf`).
    for (value, expected) in [
        (f32::INFINITY, (-0.0f32).to_bits()),
        (f32::MAX, (-0.0f32).to_bits()),
        (f32::MIN_POSITIVE, f32::NEG_INFINITY.to_bits()),
        (0.0, f32::NEG_INFINITY.to_bits()),
        (-0.0, f32::INFINITY.to_bits()),
    ] {
        let input = Tensor::scalar(value).unwrap().requires_grad(true).unwrap();
        input.rsqrt().unwrap().backward().unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
            expected
        );
    }
}
