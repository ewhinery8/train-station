//! Independent host values and slopes, and the regions where the F64 library may differ from LibTorch.

unsafe extern "C" {
    fn erf(x: f64) -> f64;
    fn erfc(x: f64) -> f64;
}

/// The platform math library's `erf`.
fn host_erf(x: f64) -> f64 {
    // SAFETY: `erf` is a pure C99 function of one double with no preconditions.
    unsafe { erf(x) }
}

/// The platform math library's `erfc`.
fn host_erfc(x: f64) -> f64 {
    // SAFETY: `erfc` is a pure C99 function of one double with no preconditions.
    unsafe { erfc(x) }
}

const TWO_OVER_SQRT_PI: f64 = core::f64::consts::FRAC_2_SQRT_PI;

/// `exp(-x^2)` from the host's `exp` of the exact high-word square and a correction; zero from 28.
fn exp_neg_square(x: f64) -> f64 {
    let magnitude = x.abs();
    if magnitude >= 28.0 {
        return 0.0;
    }

    let high = f64::from_bits(magnitude.to_bits() & 0xffff_ffff_0000_0000);
    (-(high * high)).exp() * ((high - magnitude) * (high + magnitude)).exp()
}

/// The sigmoid of `x` and of `-x` (`1 / (1 + e)` and `e / (1 + e)` with `e = exp(-|x|)`).
fn sigmoid_pair(x: f64) -> (f64, f64) {
    let e = (-x.abs()).exp();
    let (near_one, near_zero) = (1.0 / (1.0 + e), e / (1.0 + e));

    if x < 0.0 {
        (near_zero, near_one)
    } else {
        (near_one, near_zero)
    }
}

/// The host's value of each operation.
pub(super) fn host_value(name: &str, x: f64) -> f64 {
    match name {
        "erf" => host_erf(x),
        "erfc" => host_erfc(x),
        "sigmoid" => sigmoid_pair(x).0,
        "silu" => {
            if x < -708.396_418_532_264_1 {
                let half = (x * 0.5).exp();
                x * half * half
            } else if x < 0.0 {
                x * (-x.abs()).exp() / (1.0 + (-x.abs()).exp())
            } else {
                x / (1.0 + (-x).exp())
            }
        }
        _ => {
            if x < 0.0 {
                0.0
            } else {
                x
            }
        }
    }
}

/// The exact derivative of each operation from the host's `exp`.
pub(super) fn host_slope(name: &str, x: f64) -> f64 {
    match name {
        "erf" => TWO_OVER_SQRT_PI * exp_neg_square(x),
        "erfc" => -TWO_OVER_SQRT_PI * exp_neg_square(x),
        "sigmoid" => {
            let (value, complement) = sigmoid_pair(x);
            value * complement
        }
        "silu" => {
            if x < -708.396_418_532_264_1 {
                let half = (x * 0.5).exp();
                return (1.0 + x) * half * half;
            }

            let (value, complement) = sigmoid_pair(x);
            value * (1.0 + x * complement)
        }
        _ => {
            if x <= 0.0 {
                0.0
            } else {
                1.0
            }
        }
    }
}

/// Where the F64 library value may differ from LibTorch (`x` finite): ATen's `1 / (1 + exp(-x))`
/// overflows for `x <= -709.78` (`sigmoid` is zero, `silu` is `-0`).
pub(super) fn value_region(name: &str, x: f64) -> bool {
    match name {
        "sigmoid" | "silu" => x <= -709.0,
        _ => false,
    }
}

/// Where the F64 library gradient may differ from LibTorch (`x` finite): ATen's rounded
/// `x * x` (`erf`, `erfc`), rounded saved sigmoid (6 ULP at `|x| = 2`), and the cancelling
/// `1 + x (1 - s)` of `silu` near its minimum at `x = -1.278`.
pub(super) fn slope_region(name: &str, x: f64) -> bool {
    match name {
        "erf" | "erfc" | "sigmoid" => x.abs() >= 2.0,
        "silu" => x.abs() >= 2.0 || (-1.6..=-1.0).contains(&x),
        _ => false,
    }
}
