//! Scenario tables of the F64 inverse and hyperbolic families.

use super::family_scenarios;
use crate::correctness::dtype_f64::Scenario;
use crate::correctness::dtype_f64::values::{Stream, non_finite_left};

/// Arguments of the inverse and hyperbolic family spread over six magnitude bands. ATen forms the
/// gradients of `asin`, `acos`, `atanh`, `acosh` and `tanh` from `1 - x^2`, `x^2 - 1` and
/// `1 - tanh^2`, which cancel near the domain edge and past saturation (a relative error of
/// `1e-16 / (1 - x^2)` that the accurate library forms do not share), so the shared bands keep
/// those functions where the cancellation is below one part in `1e15`: `|x| <= 0.9` for the unit
/// interval, `x >= 1.5` for `acosh` and `|x| <= 1.5` for `tanh`; the edges and saturation are in
/// the forward-only special row. `sinh` and `cosh` stop at 300 (so that the squared difference of
/// two gradients stays finite in the pairwise statistics); `atan` and `asinh` reach `1e60`.
fn inverse_hyper_domain(family: &str, count: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream::new(seed);
    (0..count)
        .map(|index| {
            let band = match family {
                "asin_f64" | "acos_f64" | "atanh_f64" => [
                    (0.05, 0.9),
                    (0.5, 0.9),
                    (1.0e-3, 2.0e-3),
                    (1.0e-8, 2.0e-8),
                    (1.0e-100, 2.0e-100),
                    (0.3, 0.6),
                ][index % 6],
                "atan_f64" => [
                    (0.1, 3.0),
                    (3.0, 100.0),
                    (1.0e3, 1.0e6),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (1.0e10, 1.0e20),
                ][index % 6],
                "asinh_f64" => [
                    (0.1, 3.0),
                    (3.0, 100.0),
                    (1.0e3, 1.0e8),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (1.0e30, 1.0e60),
                ][index % 6],
                "sinh_f64" | "cosh_f64" => [
                    (0.1, 2.0),
                    (2.0, 20.0),
                    (20.0, 300.0),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (0.5, 1.0),
                ][index % 6],
                "tanh_f64" => [
                    (0.1, 1.0),
                    (0.5, 1.5),
                    (0.3, 0.9),
                    (1.0e-3, 2.0e-3),
                    (1.0e-100, 2.0e-100),
                    (0.05, 0.2),
                ][index % 6],
                _ => [
                    (1.5, 4.0),
                    (2.0, 10.0),
                    (10.0, 1000.0),
                    (1.5, 2.0),
                    (1.0e6, 1.0e9),
                    (1.0e30, 1.0e60),
                ][index % 6],
            };

            let value = stream.signed(band.0, band.1);
            if family == "acosh_f64" {
                value.abs()
            } else {
                value
            }
        })
        .collect()
}

/// Arguments that tell the branches of the inverse and hyperbolic family apart: NaNs, both
/// infinities, both zeros, one and its neighbors (the domain edge of `asin`, `acos`, `atanh` and
/// `acosh`, and the first values outside it), and, in the forward-only row (`finite_vjp` false),
/// the cancellation-prone arguments of the gradients (see `inverse_hyper_domain`), the subnormals,
/// the largest finite values, and `sinh` and `cosh` past overflow (the half-exponent branch below
/// it holds values whose pairwise statistics overflow the report; the core binary pins it). The gradient row also stops short of `1e150`, where ATen's `x * x` overflows and the
/// core binaries pin the exact quotient.
fn inverse_hyper_special(family: &str, finite_vjp: bool) -> Vec<f64> {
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
    ]);

    let one_up = f64::from_bits(1.0f64.to_bits() + 1);
    let one_down = f64::from_bits(1.0f64.to_bits() - 1);

    match family {
        "asin_f64" | "acos_f64" | "atanh_f64" | "acosh_f64" => {
            values.extend([one_up, -one_up, one_down, -one_down, 3.0, 1.0e-300]);
            if family == "acosh_f64" {
                values.extend([1.0e10, -5.0]);
            }
        }
        "atan_f64" | "asinh_f64" => values.extend([1.0e-8, 1.0e10, -1.0e20, 1.0e-300, 100.0]),
        "sinh_f64" | "cosh_f64" => values.extend([20.0, -20.0, 100.0, 1.0e-10, 1.0e-300, 300.0]),
        _ => values.extend([1.0, -1.0, 1.4, 1.0e-10, 1.0e-300]),
    }

    if !finite_vjp {
        values.extend([
            5e-324,
            -5e-324,
            1.0e-310,
            f64::MIN_POSITIVE,
            f64::MAX,
            1.0e300,
        ]);
        match family {
            "asin_f64" | "acos_f64" | "atanh_f64" => {
                values.extend([0.999_999, -0.999_999_9, 1.0 - 2f64.powi(-30), 0.99, -0.95]);
            }
            "acosh_f64" => values.extend([1.0001, 1.0 + 1.0e-9, 1.0 + 2f64.powi(-40), 1.01]),
            "sinh_f64" | "cosh_f64" => values.extend([712.0, 800.0, -800.0]),
            "tanh_f64" => values.extend([2.0, 5.0, 20.0, -20.0, 40.0, 400.0, -400.0, 1.0e5]),
            _ => values.extend([1.0e154, 1.0e155]),
        }
    }

    values
}

/// Scenarios of `asin_f64`, `acos_f64`, `atan_f64`, `sinh_f64`, `cosh_f64`, `tanh_f64`,
/// `asinh_f64`, `acosh_f64` and `atanh_f64`.
pub(in crate::correctness::dtype_f64) fn inverse_hyper_family(family: &str) -> Vec<Scenario> {
    family_scenarios(family, inverse_hyper_domain, inverse_hyper_special)
}
