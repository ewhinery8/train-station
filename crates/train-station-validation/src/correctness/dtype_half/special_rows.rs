//! Half scenarios for the sign-class, exponential and logarithm families, exact at their branches.

use crate::Fixture;
use crate::correctness::dtype_half::scenario::{operand, packed};
use crate::correctness::dtype_half::{Scenario, decode, encode};

/// `abs`, `neg` or `sign` of `a` computed on the host: exact, the sign bit cleared or flipped, or
/// `-1`, `+0` or `1` (zero for both zeros and NaN).
pub(super) fn sign_class(family: &str, a: f32) -> f32 {
    match family {
        "abs" => a.abs(),
        "neg" => -a,
        _ if a > 0.0 => 1.0,
        _ if a < 0.0 => -1.0,
        _ => 0.0,
    }
}

/// The gradient of the sign-class operations at the fixture seed `-0.5`: `seed * sign(a)` (a
/// negative zero where `sign` is zero), the negated seed, or `+0`.
pub(super) fn sign_class_gradient(family: &str, a: f32) -> f32 {
    match family {
        "abs" => -0.5 * sign_class("sign", a),
        "neg" => 0.5,
        _ => 0.0,
    }
}

/// The exponential family of `a` on the host: `exp`, `exp2` or `expm1` in F64, narrowed to F32 (the
/// candidate rounds an F32 result once to the half dtype, so the expectation does the same).
pub(super) fn exp_value(family: &str, a: f32) -> f32 {
    let a = f64::from(a);
    (match family {
        "exp" => a.exp(),
        "exp2" => a.exp2(),
        _ => a.exp_m1(),
    }) as f32
}

/// The half gradient of the exponential family at the fixture seed `-0.5`, from the half-rounded
/// output `y` as LibTorch forms it: `seed * y` (`exp`), `round(seed * y) * ln 2` (`exp2`, the first
/// product keeps its half rounding) and `seed * (y + 1)` (`expm1`).
pub(super) fn exp_gradient(family: &str, y: f32, brain: bool) -> f32 {
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;

    match family {
        "exp" => -0.5 * y,
        "exp2" => rounded(-0.5 * y) * std::f32::consts::LN_2,
        _ => -0.5 * (y + 1.0),
    }
}

/// The arguments, exact in both half dtypes, where the exponential family changes branch: both
/// infinities, both zeros, NaNs of both signs, the smallest F16 subnormal, and the arguments where
/// the result overflows or underflows one dtype but not the other.
fn exp_special_values(family: &str) -> Vec<f32> {
    let nan = f32::NAN;
    let mut values = vec![
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
    ];

    values.extend(if family == "exp2" {
        [15.0, 16.0, -24.0, -25.0, -26.0, 127.0, 128.0, 200.0, -200.0]
    } else {
        [11.0, 12.0, -17.0, -20.0, 88.0, 89.0, 100.0, -100.0, 10.0]
    });
    values.extend([nan, -nan]);

    values
}

pub(super) fn exp_special(family: &str, brain: bool) -> Scenario {
    let mut values = exp_special_values(family);

    // LibTorch's BF16 `exp` family returns a NaN whose sign differs from the candidate's for a
    // negative NaN input (as BF16 `neg`): a payload difference only, and the comparison is
    // exact bytes, so the BF16 row leaves the two NaNs out (F16 and the native F32 rows keep them).
    if brain {
        values.truncate(values.len() - 2);
    }

    let count = values.len();
    let shape = [count];
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
    let (base, tensor) = operand("left", &values, &shape, (brain, false));

    let output: Vec<_> = values
        .iter()
        .map(|&a| rounded(exp_value(family, a)))
        .collect();

    let gradient: Vec<_> = output
        .iter()
        .map(|&y| exp_gradient(family, y, brain))
        .collect();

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

/// The logarithm family of `a` on the host: `ln`, `log2`, `log10` or `ln_1p` in F64, narrowed to F32
/// (the candidate rounds an F32 result once to the half dtype, so the expectation does the same).
pub(super) fn log_value(family: &str, a: f32) -> f32 {
    let wide = f64::from(a);
    let value = (match family {
        "log" => wide.ln(),
        "log2" => wide.log2(),
        "log10" => wide.log10(),
        _ => wide.ln_1p(),
    }) as f32;

    // The host's invalid-operation NaN carries the sign bit; the F32 core returns the positive
    // quiet NaN, and an argument that is itself NaN keeps its own sign through both.
    if value.is_nan() && !a.is_nan() {
        f32::NAN
    } else {
        value
    }
}

/// The half gradient of the logarithm family at the fixture seed `-0.5` as LibTorch forms it:
/// `seed / x` (`log`), `seed / round(x * ln 2)` (`log2`), `seed / round(x * ln 10)` (`log10`) and
/// `seed / round(1 + x)` (`log1p`); the divisor of the last three keeps its half rounding.
pub(super) fn log_gradient(family: &str, a: f32, brain: bool) -> f32 {
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
    let divisor = match family {
        "log" => a,
        "log2" => rounded(a * std::f32::consts::LN_2),
        "log10" => rounded(a * std::f32::consts::LN_10),
        _ => rounded(1.0 + a),
    };

    -0.5 / divisor
}

/// The arguments, exact in both half dtypes, where the logarithm family changes branch: both
/// infinities, both zeros, negative values, NaNs of both signs, one and the poles' neighbors, the
/// smallest F16 subnormal, and large powers of two. `log1p` is shifted to its pole at `-1`.
fn log_special_values(family: &str) -> Vec<f32> {
    let mut values = vec![
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        -1.0,
        -2.0,
        1.0,
        0.5,
        2.0,
        10.0,
        2f32.powi(15),
        2f32.powi(-14),
    ];

    if family == "log1p" {
        values.extend([-0.9375, -0.5, 3.0, 2f32.powi(-8)]);
    } else {
        values.extend([0.9375, 1.5, 3.0, 2f32.powi(-8)]);
    }

    let nan = f32::NAN;
    values.extend([nan, -nan]);

    values
}

pub(super) fn log_special(family: &str, brain: bool) -> Scenario {
    let mut values = log_special_values(family);

    // The comparison is exact bytes and NaN payloads differ from LibTorch's: its half logarithms
    // return an all-ones NaN for an invalid argument in BF16 (and in F16 for `log1p`; the
    // candidate the positive quiet NaN), and a negative NaN argument gives the positive quiet NaN
    // (the candidate keeps the sign). These are payload differences only, so the rows leave out
    // every invalid-argument result and the negative NaN (BF16 also the positive NaN); the F32 and
    // F64 rows and the core binary `log_family_wide` keep the NaN class and its locations.
    values.retain(|&a| {
        if a.is_nan() {
            !brain && a.is_sign_positive()
        } else {
            !log_value(family, a).is_nan()
        }
    });

    let count = values.len();
    let shape = [count];
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
    let (base, tensor) = operand("left", &values, &shape, (brain, false));

    let output: Vec<_> = values
        .iter()
        .map(|&a| rounded(log_value(family, a)))
        .collect();

    let gradient: Vec<_> = values
        .iter()
        .map(|&a| log_gradient(family, a, brain))
        .collect();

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

/// Every class the sign-class operations tell apart, exact in both half dtypes: both infinities,
/// both zeros, NaNs of both signs, the smallest F16 subnormal and values on either side of one.
pub(super) fn special(family: &str, brain: bool) -> Scenario {
    let nan = f32::NAN;
    let values = [
        f32::NEG_INFINITY,
        -1024.0,
        -2.0,
        -1.0,
        -0.5,
        -(2f32.powi(-24)),
        -0.0,
        0.0,
        2f32.powi(-24),
        0.5,
        1.0,
        2.0,
        1024.0,
        f32::INFINITY,
        nan,
        -nan,
    ];

    // LibTorch's BF16 `neg` returns the canonical positive NaN whatever the sign (its float round
    // trip canonicalizes), so a NaN sign is unspecified there and the row leaves the NaNs out.
    let nan_free = family == "neg" && brain;
    let values = if nan_free {
        &values[..values.len() - 2]
    } else {
        &values[..]
    };

    let count = values.len();
    let shape = [count];
    let (base, tensor) = operand("left", values, &shape, (brain, false));

    let output: Vec<_> = values.iter().map(|&a| sign_class(family, a)).collect();

    let gradient: Vec<_> = values
        .iter()
        .map(|&a| sign_class_gradient(family, a))
        .collect();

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
