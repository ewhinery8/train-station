//! Independent f64 oracle of the GELU value and slope, used only where the library differs from
//! LibTorch because ATen's chain loses the result (see `retained_value` and `retained_gradient`).
//! The normal CDF is the host's `erfc` for `x > -1` and the Laplace continued fraction of the
//! Mills ratio (3000 backward terms) below, with `exp(-x^2 / 2)` formed from the host's `exp` of
//! the exact high-word square; the Tanh form is the stable `x sigma(2u)` with the host's `exp`.

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const TWO_BETA: f64 = 1.595_769_121_605_730_8;
const KAPPA: f64 = 0.044_715;
const THREE_KAPPA: f64 = 0.134_145;

unsafe extern "C" {
    fn erfc(x: f64) -> f64;
}

/// The standard normal density `exp(-x^2 / 2) / sqrt(2 pi)`.
fn density(x: f64) -> f64 {
    let magnitude = x.abs();
    if magnitude >= 40.0 {
        return 0.0;
    }

    let high = f64::from_bits(magnitude.to_bits() & 0xffff_ffff_0000_0000);
    INV_SQRT_2PI
        * (-(high * high) / 2.0).exp()
        * (((high - magnitude) * (high + magnitude)) / 2.0).exp()
}

/// The standard normal CDF.
fn cdf(x: f64) -> f64 {
    if x > -1.0 {
        // SAFETY: `erfc` is a pure C99 function of one double with no preconditions.
        return 0.5 * unsafe { erfc(-x * core::f64::consts::FRAC_1_SQRT_2) };
    }

    let a = -x;
    let mut denominator = a;

    for term in (1..=3000).rev() {
        denominator = a + f64::from(term) / denominator;
    }

    density(a) / denominator
}

/// `x Phi(x)` for finite `x`.
pub fn erf_value(x: f64) -> f64 {
    x * cdf(x)
}

/// The slope `Phi(x) + x phi(x)` of finite `x` and the sum of the magnitudes of its terms.
pub fn erf_slope(x: f64) -> (f64, f64) {
    let (value, term) = (cdf(x), x * density(x));
    (value + term, value + term.abs())
}

/// `(s, 1 - s)` for `s = sigma(2u)`, `2u` the Tanh GELU argument of `x`.
fn tanh_parts(x: f64) -> (f64, f64, f64) {
    let square = x * x;
    let argument = TWO_BETA * x * (1.0 + KAPPA * square);
    let decay = (-argument.abs()).exp();
    let large = 1.0 / (1.0 + decay);
    let small = decay * large;

    if argument >= 0.0 {
        (large, small, square)
    } else {
        (small, large, square)
    }
}

/// `x sigma(2u)` for finite `x`.
pub fn tanh_value(x: f64) -> f64 {
    x * tanh_parts(x).0
}

/// The slope `s + x s (1 - s) 2u'` of finite `x` and the sum of the magnitudes of its terms.
pub fn tanh_slope(x: f64) -> (f64, f64) {
    let (rising, falling, square) = tanh_parts(x);
    let curvature = rising * falling;

    let correction = if curvature == 0.0 {
        0.0
    } else {
        x * TWO_BETA * (1.0 + THREE_KAPPA * square) * curvature
    };

    (rising + correction, rising + correction.abs())
}
