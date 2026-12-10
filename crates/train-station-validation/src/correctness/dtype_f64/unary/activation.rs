//! Scenario tables of the F64 activation and error-function families.

use super::family_scenarios;
use crate::correctness::dtype_f64::Scenario;
use crate::correctness::dtype_f64::values::{Stream, non_finite_left};

/// Arguments of `erf_f64`, `erfc_f64`, `sigmoid_f64`, `silu_f64` and `relu_f64` over six
/// magnitude bands: the logistic family reaches 600 (its slopes stay normal), `erf` and `erfc`
/// reach 20 (`exp(-x^2)` and the `erfc` tail stay normal), `relu` takes ordinary, large and tiny
/// values of both signs.
fn activation_domain(family: &str, count: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream::new(seed);
    (0..count)
        .map(|index| {
            let band = match family {
                "erf_f64" | "erfc_f64" => [
                    (0.05, 1.0),
                    (1.0, 3.0),
                    (3.0, 6.0),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (6.0, 20.0),
                ][index % 6],
                "relu_f64" => [
                    (0.1, 5.0),
                    (5.0, 1.0e6),
                    (1.0e-300, 2.0e-300),
                    (1.0e-3, 2.0e-3),
                    (1.0e100, 2.0e100),
                    (0.5, 1.0),
                ][index % 6],
                _ => [
                    (0.05, 3.0),
                    (3.0, 30.0),
                    (30.0, 600.0),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (0.5, 8.0),
                ][index % 6],
            };

            stream.signed(band.0, band.1)
        })
        .collect()
}

/// Arguments that tell the branches of the activation family apart: NaNs, both infinities, both
/// zeros, one and its neighbors, the silu slope's minimum near `-1.28`, and the saturation
/// points. The forward-only row (`finite_vjp` false) adds the subnormals, the largest finite
/// values and the tails where a gradient is subnormal or flushes (the core binaries pin those).
fn activation_special(family: &str, finite_vjp: bool) -> Vec<f64> {
    let mut values = non_finite_left();
    values.truncate(2);
    values.extend([
        f64::NEG_INFINITY,
        f64::INFINITY,
        -0.0,
        0.0,
        1.0,
        2.0,
        0.5,
        -1.0,
        -2.5,
        1.0e-300,
        -1.0e-300,
    ]);

    match family {
        "erf_f64" | "erfc_f64" => values.extend([3.0, -3.0, 6.0, -6.0, 9.5, -9.5, 0.4, 1.0e-10]),
        "relu_f64" => values.extend([1.0e300, -1.0e300, 1.0e-10, -1.0e-10]),
        _ => values.extend([
            -1.25, -1.28, 20.0, -20.0, 36.0, -36.0, 100.0, -100.0, 1.0e-10,
        ]),
    }

    if !finite_vjp {
        values.extend([
            5e-324,
            -5e-324,
            1.0e-310,
            f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
        ]);

        match family {
            "erf_f64" | "erfc_f64" => values.extend([20.0, -20.0, 25.0, 26.0, 27.0, -27.0, 100.0]),
            "relu_f64" => {}
            "silu_f64" => values.extend([700.0, -700.0, 710.0, -708.0, 800.0]),
            // ATen overflows `exp(-x)` below -709 (`sigmoid` and `silu` answer 0 and -0 where the
            // library returns the exact subnormal; the core binary pins that difference).
            _ => values.extend([700.0, -700.0, 710.0, -708.0, -745.0, 800.0, -800.0]),
        }
    }

    values
}

/// Scenarios of `erf_f64`, `erfc_f64`, `sigmoid_f64`, `silu_f64` and `relu_f64`.
pub(in crate::correctness::dtype_f64) fn activation_family(family: &str) -> Vec<Scenario> {
    family_scenarios(family, activation_domain, activation_special)
}
