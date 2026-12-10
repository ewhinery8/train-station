//! Real-coordinate formulas of the complex math oracle: the value of each function at a point.
use crate::correctness::dtype_complex::Pair;
use crate::correctness::dtype_complex::builders::{product, quotient};

pub(super) fn exp_pair(z: Pair) -> Pair {
    let magnitude = z.0.exp();
    (magnitude * z.1.cos(), magnitude * z.1.sin())
}

/// `ln |z|` for `|z|^2 = 1 + m`, with `m` formed exactly from dyadic coordinates.
pub(super) fn log_magnitude(x: f64, y: f64) -> f64 {
    let m = (x - 1.0) * (x + 1.0) + y * y;
    if m.abs() < 0.5 {
        0.5 * m.ln_1p()
    } else {
        x.hypot(y).ln()
    }
}

pub(super) fn log1p_magnitude(x: f64, y: f64) -> f64 {
    let m = x * (2.0 + x) + y * y;
    if m.abs() < 0.5 {
        0.5 * m.ln_1p()
    } else {
        (1.0 + x).hypot(y).ln()
    }
}

/// Principal square root from the stable real forms (the sign of an imaginary zero is kept).
pub(super) fn sqrt_pair(z: Pair) -> Pair {
    if z == (0.0, 0.0) {
        return z;
    }

    let modulus = z.0.hypot(z.1);
    if z.0 >= 0.0 {
        let t = (0.5 * (modulus + z.0)).sqrt();
        (t, z.1 / (2.0 * t))
    } else {
        let t = (0.5 * (modulus - z.0)).sqrt();
        (z.1.abs() / (2.0 * t), t.copysign(z.1))
    }
}

pub(super) fn sin_pair(z: Pair) -> Pair {
    (z.0.sin() * z.1.cosh(), z.0.cos() * z.1.sinh())
}

pub(super) fn cos_pair(z: Pair) -> Pair {
    (z.0.cos() * z.1.cosh(), -(z.0.sin() * z.1.sinh()))
}

pub(super) fn tan_pair(z: Pair) -> Pair {
    let denominator = z.0.cos().powi(2) + z.1.sinh().powi(2);
    (
        z.0.sin() * z.0.cos() / denominator,
        z.1.sinh() * z.1.cosh() / denominator,
    )
}

pub(super) fn conjugate(a: Pair) -> Pair {
    (a.0, -a.1)
}

/// `asin` from Kahan's form (see the module documentation).
pub(super) fn asin_pair(z: Pair) -> Pair {
    let u = sqrt_pair((1.0 - z.0, -z.1));
    let w = sqrt_pair((1.0 + z.0, z.1));
    (
        z.0.atan2(product(u, w).0),
        product(conjugate(u), w).1.asinh(),
    )
}

pub(super) fn acos_pair(z: Pair) -> Pair {
    let u = sqrt_pair((1.0 - z.0, -z.1));
    let w = sqrt_pair((1.0 + z.0, z.1));
    (2.0 * u.0.atan2(w.0), product(conjugate(w), u).1.asinh())
}

pub(super) fn asinh_pair(z: Pair) -> Pair {
    let (re, im) = asin_pair((-z.1, z.0));
    (im, -re)
}

pub(super) fn acosh_pair(z: Pair) -> Pair {
    let v = sqrt_pair((z.0 - 1.0, z.1));
    let t = sqrt_pair((z.0 + 1.0, z.1));
    (product(conjugate(v), t).0.asinh(), 2.0 * v.1.atan2(t.0))
}

pub(super) fn atanh_pair(z: Pair) -> Pair {
    if z.0 < 0.0 {
        let (re, im) = atanh_pair((-z.0, -z.1));
        return (-re, -im);
    }

    let (x, y) = z;
    (
        0.25 * (4.0 * x / ((1.0 - x) * (1.0 - x) + y * y)).ln_1p(),
        0.5 * (2.0 * y).atan2((1.0 - x) * (1.0 + x) - y * y),
    )
}

pub(super) fn atan_pair(z: Pair) -> Pair {
    let (re, im) = atanh_pair((-z.1, z.0));
    (im, -re)
}

pub(super) fn sinh_pair(z: Pair) -> Pair {
    (z.0.sinh() * z.1.cos(), z.0.cosh() * z.1.sin())
}

pub(super) fn cosh_pair(z: Pair) -> Pair {
    (z.0.cosh() * z.1.cos(), z.0.sinh() * z.1.sin())
}

/// `1 / (1 + exp(-z))` in real coordinates.
pub(super) fn sigmoid_pair(z: Pair) -> Pair {
    let e = exp_pair((-z.0, -z.1));
    quotient((1.0, 0.0), (1.0 + e.0, e.1))
}

pub(super) fn tanh_pair(z: Pair) -> Pair {
    let denominator = z.0.sinh().powi(2) + z.1.cos().powi(2);
    (
        z.0.sinh() * z.0.cosh() / denominator,
        z.1.sin() * z.1.cos() / denominator,
    )
}
