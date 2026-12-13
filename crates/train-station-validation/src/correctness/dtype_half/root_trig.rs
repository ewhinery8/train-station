//! Half rows of `sqrt`, `rsqrt`, `reciprocal`, `sin`, `cos` and `tan`: the host value in F64 (or
//! the F32 quotient the half core forms) rounded once to the half dtype, and the gradient as
//! LibTorch composes it with the rounding of every intermediate the library keeps in half.
use super::{Fixture, Scenario, decode, encode, operand, packed};

pub(super) const FAMILIES: [&str; 6] = ["sqrt", "rsqrt", "reciprocal", "sin", "cos", "tan"];

/// Rounds an F32 value to the half dtype and back.
fn rounded(value: f32, brain: bool) -> f32 {
    decode(encode(f64::from(value), brain), brain) as f32
}

/// The family of `a` on the host: the correctly rounded `sqrt`, the F32 quotients `1 / sqrt(a)` and
/// `1 / a` (the half core divides in F32 lanes), or the F64 libm function narrowed to F32 (the
/// candidate rounds an F32 result once to the half dtype, so the expectation does the same).
pub(super) fn value(family: &str, a: f32) -> f32 {
    let wide = f64::from(a);
    let result = match family {
        "sqrt" => wide.sqrt() as f32,
        "rsqrt" => 1.0 / a.sqrt(),
        "reciprocal" => 1.0 / a,
        "sin" => wide.sin() as f32,
        "cos" => wide.cos() as f32,
        _ => wide.tan() as f32,
    };

    // The host's invalid-operation NaN carries the sign bit; the F32 core returns the positive
    // quiet NaN, and an argument that is itself NaN keeps its own sign through both.
    if result.is_nan() && !a.is_nan() {
        f32::NAN
    } else {
        result
    }
}

/// The half gradient at the fixture seed `-0.5` as LibTorch composes it: `seed / (2 y)` (`sqrt`),
/// `(-0.5 seed) * (r * r * r)` (`rsqrt`), `-seed * (r * r)`
/// (`reciprocal`) with `r` the rounded `1 / sqrt(a)` or `1 / a` and every product rounded, `seed * round(cos a)`,
/// `seed * round(-sin a)` and `seed * round(1 + round(y * y))` (`tan`, `y` the rounded output).
pub(super) fn gradient(family: &str, a: f32, brain: bool) -> f32 {
    let round = |value: f32| rounded(value, brain);
    let seed = -0.5f32;

    match family {
        "sqrt" => seed / (2.0 * round(value(family, a))),
        "rsqrt" => {
            let root = round(1.0 / a.sqrt());
            // The F16 cube is formed in F32 and rounded once, the BF16 cube rounds the square.
            let square = if brain {
                round(root * root)
            } else {
                root * root
            };
            round(-0.5 * seed) * round(square * root)
        }
        "reciprocal" => {
            let root = round(1.0 / a);
            -seed * round(root * root)
        }
        "sin" => seed * round(value("cos", a)),
        "cos" => seed * round(-value("sin", a)),
        _ => {
            let y = round(value(family, a));
            seed * round(1.0 + round(y * y))
        }
    }
}

/// The arguments, exact in both half dtypes, where the family changes branch: both infinities,
/// both zeros, negative values, NaNs of both signs, one, the smallest F16 subnormal, and values
/// across the reduction range of the trigonometric functions (a thousand, 2^15 and 1.5 * 2^15).
fn special_values(family: &str) -> Vec<f32> {
    let mut values = vec![
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        2f32.powi(-14),
        -1.0,
        -2.0,
        1.0,
        0.5,
        2.0,
        10.0,
        100.0,
    ];

    if matches!(family, "sin" | "cos" | "tan") {
        values.extend([
            1.5,
            3.0,
            1000.0,
            -1000.0,
            2f32.powi(15),
            49152.0,
            2f32.powi(-8),
        ]);
    } else {
        values.extend([0.9375, 3.0, 2f32.powi(15), 49152.0, 2f32.powi(-8), -0.5]);
    }

    let nan = f32::NAN;
    values.extend([nan, -nan]);

    values
}

/// Element counts of the `rsqrt` rows: whole blocks of 64 elements (two vectors of the widest half
/// vector), because ATen's scalar tail rounds `sqrt` and the quotient separately where its vector
/// form divides once, so LibTorch's own result (and the gradient it saves) differs by a half ULP
/// at tail positions that no vectorized kernel here reproduces.
pub(super) const RSQRT_COUNTS: [usize; 4] = [64, 128, 1024, 4096];

/// `values` cycled to a whole number of 64-element blocks (see `RSQRT_COUNTS`).
pub(super) fn padded(values: &[f32]) -> Vec<f32> {
    let total = values.len().div_ceil(64) * 64;
    values.iter().copied().cycle().take(total).collect()
}

/// The row of every branch argument. The comparison is exact bytes and NaN payloads differ from
/// LibTorch's (its half roots and trigonometric functions return an all-ones NaN for an invalid
/// argument, and a negative NaN argument gives the positive quiet NaN where the candidate keeps
/// the sign), so the row leaves out every invalid-argument result and the negative NaN (BF16 also
/// the positive NaN); the F32 and F64 rows and the core binaries keep the NaN class and
/// its locations.
pub(super) fn special(family: &str, brain: bool) -> Scenario {
    let mut values = special_values(family);

    values.retain(|&a| {
        if a.is_nan() {
            // LibTorch's vectorized `rsqrt` gradient of a NaN is the negative NaN (the scalar
            // tail gives the positive one) and its F16 trigonometric functions return a NaN of
            // another payload, so those rows have no NaN at all (`sqrt` and `reciprocal` keep the
            // positive one in F16).
            !brain && a.is_sign_positive() && matches!(family, "sqrt" | "reciprocal")
        } else {
            !value(family, a).is_nan()
        }
    });

    if family == "rsqrt" {
        values = padded(&values);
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
