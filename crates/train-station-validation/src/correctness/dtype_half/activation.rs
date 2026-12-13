//! Half rows of `erf`, `erfc`, `sigmoid`, `silu` and `relu`: the host value in F64 narrowed to F32
//! and rounded once to the half dtype (the candidate rounds an F32 result once), and the gradient
//! as LibTorch composes it. `erf` and `erfc` differentiate as ordinary half tensor operations
//! (`scale * exp(-x^2) * seed`, every intermediate rounded to half); `sigmoid_backward` reads the
//! half-rounded output; `silu_backward` is one float expression of the input; `relu` passes the
//! seed where `x > 0` and is `+0` elsewhere.
use super::{Fixture, Scenario, decode, encode, operand, packed};
use crate::correctness::oracle::{libm_erf, libm_erfc, sigmoid_f64, silu_f64};

pub(super) const FAMILIES: [&str; 5] = ["erf", "erfc", "sigmoid", "silu", "relu"];

/// Rounds an F32 value to the half dtype and back.
fn rounded(value: f32, brain: bool) -> f32 {
    decode(encode(f64::from(value), brain), brain) as f32
}

/// The family of `a` on the host in F64, narrowed to F32.
pub(super) fn value(family: &str, a: f32) -> f32 {
    let x = f64::from(a);
    (match family {
        "erf" => libm_erf(x),
        "erfc" => libm_erfc(x),
        "sigmoid" => sigmoid_f64(x),
        "silu" => silu_f64(x),
        _ => {
            // ReLU selects the input word, including its negative zero.
            return f32::from_bits(if a < 0.0 { 0 } else { a.to_bits() });
        }
    }) as f32
}

/// `exp(-v)` in F32 from the host (the candidate's float exponential is correct to a few ulp of
/// F32, which the half rounding after it absorbs).
fn exp_negated(v: f32) -> f32 {
    (-f64::from(v)).exp() as f32
}

/// The half gradient at the fixture seed `-0.5`: `erf` and `erfc` `round(round(round(exp(-round(x
/// x))) * scale) * seed)` with `scale = +-2/sqrt(pi)` in F32, `sigmoid` `seed * (1 - y) * y` (in F32 for BF16, rounded after each operation for F16)
/// with `y` the half-rounded sigmoid, `silu` `seed * s * (1 + x * (1 - s))` in F32 with
/// `s = 1 / (1 + exp(-x))`, `relu` `seed` where `x > 0` else `+0`.
pub(super) fn gradient(family: &str, a: f32, brain: bool) -> f32 {
    let round = |value: f32| rounded(value, brain);
    let seed = -0.5f32;

    match family {
        "erf" | "erfc" => {
            let scale = std::f64::consts::FRAC_2_SQRT_PI as f32;
            let scale = if family == "erf" { scale } else { -scale };
            let square = round(a * a);
            let exponential = round(exp_negated(square));
            let slope = round(exponential * scale);
            slope * seed
        }
        "sigmoid" => {
            let y = round(value("sigmoid", a));
            if brain {
                seed * (1.0 - y) * y
            } else {
                // ATen's F16 kernel is `a * (Half(1) - b) * b` in the half type: three roundings.
                round(round(seed * round(1.0 - y)) * y)
            }
        }
        "silu" => {
            let s = 1.0 / (1.0 + exp_negated(a));
            seed * s * (1.0 + a * (1.0 - s))
        }
        _ => {
            if a > 0.0 {
                seed
            } else {
                0.0
            }
        }
    }
}

/// The arguments, exact in both half dtypes, where the family changes branch: both infinities,
/// both zeros, the smallest F16 subnormal, one, the saturation points and the tails.
fn special_values() -> Vec<f32> {
    vec![
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        2f32.powi(-14),
        2f32.powi(-8),
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        3.0,
        -3.0,
        6.0,
        -6.0,
        10.0,
        -10.0,
        20.0,
        -20.0,
        100.0,
        -100.0,
    ]
}

/// The row of every branch argument. The comparison is exact bytes and the NaN payloads of
/// LibTorch's half functions differ from the candidate's, so the row leaves out every argument
/// with a NaN value or gradient (`silu` at an infinity; the F32 and F64 rows and the core
/// binaries keep the NaN class and its locations).
pub(super) fn special(family: &str, brain: bool) -> Scenario {
    let mut values = special_values();
    values.retain(|&a| !value(family, a).is_nan() && !gradient(family, a, brain).is_nan());

    // ATen's half `erf` is an approximation with an absolute error near 1.5e-7, a few half ulp for
    // a result below 2^-6, where the library returns the correctly rounded value (the core binary
    // `unary_erf_sigmoid_relu_wide` pins that difference), so the row keeps the larger arguments.
    if family == "erf" {
        values.retain(|&a| a.abs() >= 0.25 || a == 0.0);
    }

    let count = values.len();
    let shape = [count];
    let (base, tensor) = operand("left", &values, &shape, (brain, false));

    let output: Vec<_> = values
        .iter()
        .map(|&a| rounded(value(family, a), brain))
        .collect();
    let gradient: Vec<_> = values.iter().map(|&a| gradient(family, a, brain)).collect();

    Scenario {
        name: format!("half_{}_special", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(vec![base], vec![tensor]),
        output: packed(&output, &shape, brain, false),
        gradients: vec![packed(&gradient, &shape, brain, false)],
        attributes: Vec::new(),
        seed: vec![-0.5; count],
        brain,
    }
}

#[cfg(test)]
mod tests;
