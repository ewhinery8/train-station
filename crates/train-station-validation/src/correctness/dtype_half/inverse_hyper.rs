//! Half rows of `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh` and `atanh`: the
//! host value in F64 narrowed to F32 and rounded once to the half dtype (the candidate rounds an
//! F32 result once), and the gradient as LibTorch composes it with the rounding of every
//! intermediate that ATen keeps in half (`tanh_backward` keeps only its output).
use super::{Fixture, Scenario, decode, encode, operand, packed};

pub(super) const FAMILIES: [&str; 9] = [
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
];

/// Rounds an F32 value to the half dtype and back.
fn rounded(value: f32, brain: bool) -> f32 {
    decode(encode(f64::from(value), brain), brain) as f32
}

/// The family of `a` on the host in F64 (`acosh` and `atanh` through `ln_1p`, which does not cancel
/// near one), narrowed to F32.
pub(super) fn value(family: &str, a: f32) -> f32 {
    let x = f64::from(a);
    let result = match family {
        "asin" => x.asin(),
        "acos" => x.acos(),
        "atan" => x.atan(),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "tanh" => x.tanh(),
        "asinh" => x.asinh(),
        "acosh" => {
            if x < 1.0 {
                f64::NAN
            } else {
                let below = x - 1.0;
                (below + (2.0 * below + below * below).sqrt()).ln_1p()
            }
        }
        _ => (0.5 * ((2.0 * x.abs()) / (1.0 - x.abs())).ln_1p()).copysign(x),
    };
    result as f32
}

/// The half gradient at the fixture seed `-0.5` as LibTorch composes it, every operation rounded to
/// the half dtype: `asin` `seed * rsqrt(-x * x + 1)`, `acos` `seed * -rsqrt(-x * x + 1)`, `atan`
/// `seed / (x * x + 1)`, `asinh` `seed * rsqrt(x * x + 1)`, `acosh` `seed * rsqrt(x * x - 1)`,
/// `atanh` `seed / (1 - x * x)`, `sinh` `seed * round(cosh x)`, `cosh` `seed * round(sinh x)` and
/// `tanh` `seed * (1 - y * y)` formed in F32 from the rounded output `y`.
pub(super) fn gradient(family: &str, a: f32, brain: bool) -> f32 {
    let round = |value: f32| rounded(value, brain);
    let seed = -0.5f32;
    let square = round(a * a);

    match family {
        "asin" => seed * round(1.0 / round(-square + 1.0).sqrt()),
        "acos" => seed * -round(1.0 / round(-square + 1.0).sqrt()),
        "atan" => seed / round(square + 1.0),
        "asinh" => seed * round(1.0 / round(square + 1.0).sqrt()),
        "acosh" => seed * round(1.0 / round(square - 1.0).sqrt()),
        "atanh" => seed / round(1.0 - square),
        "sinh" => seed * round(value("cosh", a)),
        "cosh" => seed * round(value("sinh", a)),
        _ => {
            let y = round(value("tanh", a));
            seed * (1.0 - y * y)
        }
    }
}

/// Whether the half gradient goes through ATen's `rsqrt` (`asin`, `acos`, `asinh`, `acosh`), whose
/// scalar tail rounds the root and the quotient separately: those rows use whole blocks of 64
/// elements, as the `rsqrt` rows do (see `half_root_trig::RSQRT_COUNTS`).
pub(super) fn whole_blocks(family: &str) -> bool {
    matches!(family, "asin" | "acos" | "asinh" | "acosh")
}

/// The argument of element `step` of a repeating 17-step ramp (exact in both half dtypes): the
/// closed unit interval in steps of an eighth for the functions on it, `[1, 3]` for `acosh`.
pub(super) fn ramp(family: &str, step: f32) -> f32 {
    if family == "acosh" {
        (step + 8.0) * 0.125
    } else {
        (step - 8.0) * 0.125
    }
}

/// The arguments, exact in both half dtypes, where the family changes branch: both infinities,
/// both zeros, one, the smallest F16 subnormal, the edges of the unit interval and the first
/// values outside it, and the large values where the hyperbolic functions overflow F16 (12) and
/// the others saturate.
fn special_values(family: &str) -> Vec<f32> {
    let mut values = vec![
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
        0.9921875,
        -0.9921875,
        1.0078125,
        3.0,
        10.0,
        100.0,
    ];

    if matches!(family, "sinh" | "cosh" | "tanh") {
        values.extend([11.0, 12.0, -12.0, 2f32.powi(15)]);
    } else {
        values.extend([1000.0, 2f32.powi(15), 49152.0]);
    }

    values
}

/// The row of every branch argument. The comparison is exact bytes and the NaN payloads of
/// LibTorch's half functions differ from the candidate's, so the row leaves out every
/// invalid-argument result (the F32 and F64 rows and the core binaries keep the NaN class and its
/// locations).
pub(super) fn special(family: &str, brain: bool) -> Scenario {
    let mut values = special_values(family);
    values.retain(|&a| !value(family, a).is_nan());

    if whole_blocks(family) {
        values = super::root_trig::padded(&values);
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
