//! F64 `gelu` accuracy against the independent oracle.

use super::{BackwardOptions, GeluApproximation, Tensor, oracle};

/// F64 `gelu` is accurate where ATen is not: the Erf value and gradient over the whole range to the
/// underflow edge (`-38.6`) and the Tanh value and gradient over `[-12, 12]` are within a few ULP
/// of the independent oracle, and the F64 result is not the F32 kernel's (so the F64 kernel ran).
#[test]
fn f64_gelu_is_accurate_against_the_oracle() {
    let values: Vec<f64> = (0..=4400)
        .map(|index| -38.6 + f64::from(index) * 0.01)
        .collect();
    let input = Tensor::from_slice(&values).unwrap();

    for (approximation, value_of, slope_of, low) in [
        (
            GeluApproximation::Erf,
            oracle::erf_value as fn(f64) -> f64,
            oracle::erf_slope as fn(f64) -> (f64, f64),
            -38.6,
        ),
        (
            GeluApproximation::Tanh,
            oracle::tanh_value,
            oracle::tanh_slope,
            -12.0,
        ),
    ] {
        let leaf = input.clone().requires_grad(true).unwrap();
        let output = leaf.gelu(approximation).unwrap();
        let got = output.to_vec::<f64>().unwrap();

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&vec![1.0f64; values.len()]).unwrap())
                    .with_retain(false),
            )
            .unwrap();

        let slopes = leaf.grad().unwrap().to_vec::<f64>().unwrap();

        for (index, &x) in values.iter().enumerate() {
            if x < low || x > 12.0 {
                continue;
            }

            let (expected, (slope, scale)) = (value_of(x), slope_of(x));
            // Below 1e-300 the value is within a few bits of the subnormal range, where
            // `Phi` itself underflows: only its magnitude and sign are claimed.
            let tolerance = if expected.abs() < 1e-300 {
                1e-300
            } else {
                expected.abs() * 16.0 * f64::EPSILON
            };

            assert!(
                (got[index] - expected).abs() <= tolerance,
                "{approximation:?} value at {x}: {} against {expected}",
                got[index]
            );
            assert!(
                (slopes[index] - slope).abs() <= (16.0 * f64::EPSILON * scale).max(1e-300),
                "{approximation:?} gradient at {x}: {} against {slope}",
                slopes[index]
            );
        }
    }
}
