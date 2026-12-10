//! Scenario tables of the F64 root and trigonometric families.

use super::family_scenarios;
use crate::correctness::dtype_f64::Scenario;
use crate::correctness::dtype_f64::values::{Stream, non_finite_left};

/// Whether the family is a root or reciprocal (positive domain) rather than a trigonometric one.
fn is_root(family: &str) -> bool {
    matches!(family, "sqrt_f64" | "rsqrt_f64" | "reciprocal_f64")
}

/// Arguments of the root and trigonometric family spread over six magnitude bands. The roots take
/// ordinary, near-one, small, large, tiny and huge positive values (the reciprocal also negative
/// ones; the tiny and huge bands stop at `1e-50` and `1e50` so that the squared difference of two
/// gradients of `x^-2` stays finite in the pairwise statistics); the trigonometric functions take ordinary, quadrant-sized, hundreds, the thousands of
/// the large reduction, past the host-repair limit (1.6e6) up to `1e12`, and tiny values.
fn root_trig_domain(family: &str, count: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream::new(seed);
    (0..count)
        .map(|index| {
            if is_root(family) {
                let (low, high) = match index % 6 {
                    0 => (0.5, 4.0),
                    1 => (0.999, 1.001),
                    2 => (1.0e-3, 2.0e-3),
                    3 => (1.0e6, 1.0e7),
                    4 => (1.0e-50, 2.0e-50),
                    _ => (1.0e50, 2.0e50),
                };

                let value = stream.signed(low, high);
                if family == "reciprocal_f64" {
                    value
                } else {
                    value.abs()
                }
            } else {
                let (low, high) = match index % 6 {
                    0 => (0.25, 1.5),
                    1 => (1.6, 6.5),
                    2 => (7.0, 400.0),
                    3 => (1.0e3, 1.0e5),
                    4 => (2.0e6, 1.0e12),
                    _ => (1.0e-200, 2.0e-200),
                };
                stream.signed(low, high)
            }
        })
        .collect()
}

/// Arguments that tell the branches of the family apart: both infinities, NaNs of both signs,
/// both zeros, negative roots, one and its neighbors, the subnormals, the largest finite value
/// and, for the trigonometric functions, the reduction boundaries (`pi/2` multiples' neighbors,
/// `2^20 pi/2`, the host-repair limit and its neighbors). `finite_vjp` keeps the arguments whose
/// gradient has no overflow or flush branch (those are pinned by the core binaries).
fn root_trig_special(family: &str, finite_vjp: bool) -> Vec<f64> {
    let mut values = non_finite_left();
    values.truncate(2);
    values.extend([f64::NEG_INFINITY, f64::INFINITY, -0.0, 0.0, 1.0, 2.0, 0.5]);

    if is_root(family) {
        values.extend([-1.0, -2.5, 1.0e-50, 1.0e50, 4.0, 1.0e6]);
        if family == "reciprocal_f64" {
            values.extend([-1.0e-50, -1.0e50]);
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
        }
    } else {
        let half_pi = std::f64::consts::FRAC_PI_2;
        values.extend([-1.0, -2.5, 3.0, 1.0e5, 6.0, -100.0]);
        values.extend([half_pi, -half_pi, std::f64::consts::PI, 1.0e-300]);

        let limit = 1_647_099.0;
        values.extend([limit - 1.0, limit, limit + 1.0, 1.0e8, -1.0e10, 1.0e22]);

        if !finite_vjp {
            values.extend([
                5e-324,
                -5e-324,
                1.0e-310,
                f64::MIN_POSITIVE,
                f64::MAX,
                -f64::MAX,
            ]);
        }
    }

    values
}

/// Scenarios of `sqrt_f64`, `rsqrt_f64`, `reciprocal_f64`, `sin_f64`, `cos_f64` and `tan_f64`.
pub(in crate::correctness::dtype_f64) fn root_trig_family(family: &str) -> Vec<Scenario> {
    family_scenarios(family, root_trig_domain, root_trig_special)
}
