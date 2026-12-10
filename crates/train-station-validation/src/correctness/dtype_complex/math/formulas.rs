//! Value, derivative and domain of each complex math function, from the real-coordinate formulas.
use std::f64::consts::{LN_2, LN_10};

use crate::correctness::dtype_complex::Pair;
use crate::correctness::dtype_complex::builders::{product, quotient};
use crate::correctness::dtype_complex::math::pairs::{
    acos_pair, acosh_pair, asin_pair, asinh_pair, atan_pair, atanh_pair, cos_pair, cosh_pair,
    exp_pair, log_magnitude, log1p_magnitude, sigmoid_pair, sin_pair, sinh_pair, sqrt_pair,
    tan_pair, tanh_pair,
};

/// Value of the function at `z` (`abs` returns its magnitude in the first component).
pub(super) fn value(family: &str, z: Pair) -> Pair {
    match family {
        "abs" => (z.0.hypot(z.1), 0.0),
        "neg" => (-z.0, -z.1),
        "exp" => exp_pair(z),
        "exp2" => exp_pair((LN_2 * z.0, LN_2 * z.1)),
        "expm1" => (
            z.0.exp_m1() * z.1.cos() - 2.0 * (0.5 * z.1).sin().powi(2),
            z.0.exp() * z.1.sin(),
        ),
        "log" => (log_magnitude(z.0, z.1), z.1.atan2(z.0)),
        "log2" => (log_magnitude(z.0, z.1) / LN_2, z.1.atan2(z.0) / LN_2),
        "log10" => (log_magnitude(z.0, z.1) / LN_10, z.1.atan2(z.0) / LN_10),
        "log1p" => (log1p_magnitude(z.0, z.1), z.1.atan2(1.0 + z.0)),
        "sqrt" => sqrt_pair(z),
        "rsqrt" => quotient((1.0, 0.0), sqrt_pair(z)),
        "reciprocal" => quotient((1.0, 0.0), z),
        "sin" => sin_pair(z),
        "cos" => cos_pair(z),
        "tan" => tan_pair(z),
        "asin" => asin_pair(z),
        "acos" => acos_pair(z),
        "atan" => atan_pair(z),
        "sinh" => sinh_pair(z),
        "cosh" => cosh_pair(z),
        "tanh" => tanh_pair(z),
        "asinh" => asinh_pair(z),
        "acosh" => acosh_pair(z),
        "sigmoid" => sigmoid_pair(z),
        "silu" => product(z, sigmoid_pair(z)),
        _ => atanh_pair(z),
    }
}

/// The holomorphic derivative `f'(z)` (`abs` uses `sgn`, handled by the caller).
pub(super) fn derivative(family: &str, z: Pair) -> Pair {
    let inverse = |shifted: Pair, scale: f64| {
        let q = quotient((1.0, 0.0), shifted);
        (q.0 / scale, q.1 / scale)
    };

    match family {
        "neg" => (-1.0, 0.0),
        "exp" | "expm1" => exp_pair(z),
        "exp2" => {
            let e = exp_pair((LN_2 * z.0, LN_2 * z.1));
            (e.0 * LN_2, e.1 * LN_2)
        }
        "log" => inverse(z, 1.0),
        "log2" => inverse(z, LN_2),
        "log10" => inverse(z, LN_10),
        "log1p" => inverse((1.0 + z.0, z.1), 1.0),
        "sqrt" => quotient((1.0, 0.0), {
            let root = sqrt_pair(z);
            (2.0 * root.0, 2.0 * root.1)
        }),
        "rsqrt" => {
            let q = quotient(value("rsqrt", z), z);
            (-0.5 * q.0, -0.5 * q.1)
        }
        "reciprocal" => {
            let r = quotient((1.0, 0.0), z);
            (-(r.0 * r.0 - r.1 * r.1), -(2.0 * r.0 * r.1))
        }
        "sin" => cos_pair(z),
        "cos" => {
            let s = sin_pair(z);
            (-s.0, -s.1)
        }
        "tan" => {
            let c = cos_pair(z);
            quotient((1.0, 0.0), (c.0 * c.0 - c.1 * c.1, 2.0 * c.0 * c.1))
        }
        "asin" | "acos" => {
            let q = quotient((1.0, 0.0), sqrt_pair(one_minus_square(z)));
            if family == "asin" { q } else { (-q.0, -q.1) }
        }
        "atan" => quotient((1.0, 0.0), one_plus_square(z)),
        "asinh" => quotient((1.0, 0.0), sqrt_pair(one_plus_square(z))),
        "acosh" => quotient(
            (1.0, 0.0),
            product(
                sqrt_pair((z.0 + 1.0, z.1 + 0.0)),
                sqrt_pair((z.0 - 1.0, z.1 + 0.0)),
            ),
        ),
        "atanh" => quotient((1.0, 0.0), one_minus_square(z)),
        "sinh" => cosh_pair(z),
        "cosh" => sinh_pair(z),
        // LibTorch's `sigmoid_backward` forms `(1 - y) y` from the rounded output.
        "sigmoid" => {
            let y = sigmoid_pair(z);
            product((1.0 - y.0, -y.1), y)
        }
        "silu" => unreachable!("complex silu has no gradient row"),
        _ => {
            let c = cosh_pair(z);
            quotient((1.0, 0.0), product(c, c))
        }
    }
}

/// `1 - z^2` as LibTorch's `-z * z + 1` leaves it: the imaginary zero is `+0` (the added scalar
/// is the complex `(1, 0)`), whichever sign the product had, and that sign picks the branch of the
/// square root on the real axis past `+-1`.
fn one_minus_square(z: Pair) -> Pair {
    ((1.0 - z.0) * (1.0 + z.0) + z.1 * z.1, 0.0 - 2.0 * z.0 * z.1)
}

/// `1 + z^2` with the imaginary zero `+0` (see `one_minus_square`).
fn one_plus_square(z: Pair) -> Pair {
    (1.0 + (z.0 - z.1) * (z.0 + z.1), 2.0 * z.0 * z.1 + 0.0)
}

/// Whether the function is defined (finite) at `z`.
pub(super) fn defined(family: &str, z: Pair) -> bool {
    match family {
        "log" | "log2" | "log10" => z != (0.0, 0.0),
        "log1p" => (1.0 + z.0, z.1) != (0.0, 0.0),
        "sqrt" | "rsqrt" | "reciprocal" => z != (0.0, 0.0),
        // The derivative is infinite at `+-1` (`asin`, `acos`, `acosh`, `atanh`) and at `+-i`
        // (`atan`, `asinh`).
        "asin" | "acos" | "acosh" | "atanh" => !(z.0.abs() == 1.0 && z.1 == 0.0),
        "atan" | "asinh" => !(z.0 == 0.0 && z.1.abs() == 1.0),
        _ => true,
    }
}
