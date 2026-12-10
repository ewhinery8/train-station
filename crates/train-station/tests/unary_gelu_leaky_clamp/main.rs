//! R03.03c12: `gelu` (both approximations), `leaky_relu`, `clamp` and their underscore forms against
//! LibTorch 2.14 at the public contract on F32. The tables are the F32 bit patterns of the native
//! probe `r03-03c12-probe.cpp`: `gelu` over a 49-value special grid at six seeds, `leaky_relu` over
//! the same grid for eleven slope classes at four seeds, `clamp` over fifteen input classes for
//! fifteen bound pairs at four seeds. A finite value or gradient agrees within a few ULP; zeros,
//! infinities and NaN classes agree exactly, including the sign of a zero.
#![allow(clippy::min_ident_chars)]
mod forms;
mod tables;

use train_station::{
    BackwardOptions, ErrorKind, GeluApproximation, SliceRange, Tensor, TensorError, no_grad,
};

use tables::{
    CLAMP_BOUNDS, CLAMP_GRAD_0, CLAMP_GRAD_1, CLAMP_GRAD_2, CLAMP_GRAD_3, CLAMP_INPUTS,
    CLAMP_VALUE, GELU_ERF_GRAD_0, GELU_ERF_GRAD_1, GELU_ERF_GRAD_2, GELU_ERF_GRAD_3,
    GELU_ERF_GRAD_4, GELU_ERF_GRAD_5, GELU_ERF_VALUE, GELU_TANH_GRAD_0, GELU_TANH_GRAD_1,
    GELU_TANH_GRAD_2, GELU_TANH_GRAD_3, GELU_TANH_GRAD_4, GELU_TANH_GRAD_5, GELU_TANH_VALUE,
    LEAKY_GRAD_0, LEAKY_GRAD_1, LEAKY_GRAD_2, LEAKY_GRAD_3, LEAKY_VALUE, SEEDS, SLOPES, VALUES,
};

fn floats(words: &[u32]) -> Vec<f32> {
    words.iter().map(|&word| f32::from_bits(word)).collect()
}

fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

fn tracked(values: &[f32]) -> Tensor {
    tensor(values, &[values.len()]).requires_grad(true).unwrap()
}

fn gradient_of(apply: &dyn Fn(&Tensor) -> Tensor, values: &[f32], seed: f32) -> Vec<f32> {
    let input = tracked(values);
    apply(&input)
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(&vec![seed; values.len()], &[values.len()]))
                .with_retain(false),
        )
        .unwrap();
    input.grad().expect("gradient").to_vec::<f32>().unwrap()
}

fn value_of(apply: &dyn Fn(&Tensor) -> Tensor, values: &[f32]) -> Vec<f32> {
    apply(&tensor(values, &[values.len()]))
        .to_vec::<f32>()
        .unwrap()
}

/// `actual` agrees with the LibTorch word: NaN with NaN, an infinity or a zero bit for bit, a
/// finite value within `limit` ULP and of the same sign.
fn agrees(actual: f32, word: u32, limit: u32) -> bool {
    let wanted = f32::from_bits(word);
    if wanted.is_nan() {
        return actual.is_nan();
    }

    if wanted.is_infinite() || wanted == 0.0 {
        return actual.to_bits() == word;
    }

    actual.is_sign_negative() == wanted.is_sign_negative()
        && actual.is_finite()
        && actual.to_bits().abs_diff(wanted.to_bits()) <= limit
}

/// How actual values are compared: the inputs they came from, the ULP distance a finite value may
/// differ by, and the inputs where a difference is excused.
struct Compare<'a> {
    inputs: &'a [f32],
    limit: u32,
    excused: &'a dyn Fn(f32, f32) -> bool,
}

/// Differences between `(actual, wanted)` not covered by the comparison's excuse, named by index
/// and input.
fn differences(
    label: &str,
    (actual, wanted): (&[f32], &[u32]),
    compare: &Compare<'_>,
) -> Vec<String> {
    let Compare {
        inputs,
        limit,
        excused,
    } = compare;

    assert_eq!(actual.len(), wanted.len(), "{label}: length");

    actual
        .iter()
        .zip(wanted)
        .zip(inputs.iter().cycle())
        .enumerate()
        .filter(|&(_, ((&got, &word), &input))| !agrees(got, word, *limit) && !excused(input, got))
        .map(|(index, ((&got, &word), &input))| {
            format!(
                "{label}[{index}] x={input:?} {got:?} ({:#010x}) vs {:?} ({word:#010x})",
                got.to_bits(),
                f32::from_bits(word)
            )
        })
        .collect()
}

fn assert_none(wrong: &[String]) {
    assert!(
        wrong.is_empty(),
        "{} differ: {}",
        wrong.len(),
        wrong.join("; ")
    );
}

/// The standard normal CDF and density in f64: the Maclaurin series of `erf` for `|x| < 2` and
/// the Mills-ratio continued fraction beyond, so the lower tail keeps its relative accuracy.
fn normal(x: f64) -> (f64, f64) {
    let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let magnitude = x.abs();

    if magnitude < 2.0 {
        let (mut term, mut sum) = (x, x);

        for n in 1..80 {
            term *= -x * x / (2.0 * f64::from(n));
            sum += term / f64::from(2 * n + 1);
        }

        return (0.5 + sum / (2.0 * std::f64::consts::PI).sqrt(), density);
    }

    let mut fraction = magnitude;
    for k in (1..4000).rev() {
        fraction = magnitude + f64::from(k) / fraction;
    }

    let tail = density / fraction;
    (if x < 0.0 { tail } else { 1.0 - tail }, density)
}

/// `sigmoid(t)` without cancellation.
fn sigmoid(t: f64) -> f64 {
    let decay = (-t.abs()).exp();
    if t >= 0.0 {
        1.0 / (1.0 + decay)
    } else {
        decay / (1.0 + decay)
    }
}

/// Exact GELU `(value, slope)` in f64.
fn gelu_exact(approximate: GeluApproximation, x: f64) -> (f64, f64) {
    match approximate {
        GeluApproximation::Erf => {
            let (cdf, density) = normal(x);
            (x * cdf, cdf + x * density)
        }
        GeluApproximation::Tanh => {
            let beta = 2.0 * (2.0 / std::f64::consts::PI).sqrt();
            let argument = beta * x * (1.0 + 0.044_715 * x * x);
            let rising = sigmoid(argument);
            let falling = sigmoid(-argument);
            let correction = x * beta * (1.0 + 0.134_145 * x * x) * rising * falling;

            (
                x * rising,
                rising
                    + if rising * falling == 0.0 {
                        0.0
                    } else {
                        correction
                    },
            )
        }
    }
}

/// `got` is the exact f64 result rounded to f32 within `ulps`, a zero of either sign when the
/// exact value rounds to zero.
fn exact_within(got: f32, exact: f64, ulps: u32) -> bool {
    let wanted = exact as f32;
    if wanted.is_nan() {
        return got.is_nan();
    }

    if wanted == 0.0 {
        return got == 0.0;
    }

    got.is_finite()
        && wanted.is_finite()
        && got.is_sign_negative() == wanted.is_sign_negative()
        && got.to_bits().abs_diff(wanted.to_bits()) <= ulps
        || got.to_bits() == wanted.to_bits()
}

type Region = fn(f32) -> bool;

/// One GELU form with its LibTorch tables and the inputs where LibTorch's rounded chain
/// (`0.5 x (1 + erf(x / sqrt 2))`, `1 + tanh(u)` and their derivatives) loses the value or
/// overflows; there the library must instead be within 2 ULP of the exact f64 result.
struct GeluCase {
    name: &'static str,
    approximate: GeluApproximation,
    value: &'static [u32],
    grads: [&'static [u32]; 6],
    value_region: Region,
    grad_region: Region,
}

fn gelu_cases() -> [GeluCase; 2] {
    [
        GeluCase {
            name: "gelu erf",
            approximate: GeluApproximation::Erf,
            value: GELU_ERF_VALUE,
            grads: [
                GELU_ERF_GRAD_0,
                GELU_ERF_GRAD_1,
                GELU_ERF_GRAD_2,
                GELU_ERF_GRAD_3,
                GELU_ERF_GRAD_4,
                GELU_ERF_GRAD_5,
            ],
            value_region: |x| x <= -2.0,
            grad_region: |x| x <= -0.5,
        },
        GeluCase {
            name: "gelu tanh",
            approximate: GeluApproximation::Tanh,
            value: GELU_TANH_VALUE,
            grads: [
                GELU_TANH_GRAD_0,
                GELU_TANH_GRAD_1,
                GELU_TANH_GRAD_2,
                GELU_TANH_GRAD_3,
                GELU_TANH_GRAD_4,
                GELU_TANH_GRAD_5,
            ],
            value_region: |x| x <= -2.0,
            grad_region: |x| x <= -0.7 || x >= 5.0,
        },
    ]
}

/// Values and gradients at six seeds over the 49-value grid agree with LibTorch except in the
/// retained regions, where the library is the exact f64 result to 2 ULP.
#[test]
fn gelu_grid_values_and_seeded_gradients_match_libtorch() {
    let values = floats(VALUES);
    let mut wrong = Vec::new();

    for case in gelu_cases() {
        let approximate = case.approximate;
        let apply = |input: &Tensor| input.gelu(approximate).unwrap();

        wrong.extend(differences(
            &format!("{} value", case.name),
            (&value_of(&apply, &values), case.value),
            &Compare {
                inputs: &values,
                limit: 2,
                excused: &|input, got| {
                    (case.value_region)(input)
                        && exact_within(got, gelu_exact(approximate, f64::from(input)).0, 2)
                },
            },
        ));

        for (index, &word) in SEEDS.iter().enumerate() {
            let seed = f32::from_bits(word);

            wrong.extend(differences(
                &format!("{} seed {seed:?}", case.name),
                (&gradient_of(&apply, &values, seed), case.grads[index]),
                &Compare {
                    inputs: &values,
                    limit: 2,
                    excused: &|input, got| {
                        (case.grad_region)(input)
                            && exact_within(
                                got,
                                f64::from(seed) * gelu_exact(approximate, f64::from(input)).1,
                                2,
                            )
                    },
                },
            ));
        }
    }

    assert_none(&wrong);
}

/// Every slope class (default, zero, signed zero, one, above one, negative, subnormal, huge,
/// infinite, NaN) over the grid: values and the gradients at four seeds match LibTorch exactly.
#[test]
fn leaky_relu_slope_classes_match_libtorch() {
    let values = floats(VALUES);
    let width = values.len();
    let gradients = [LEAKY_GRAD_0, LEAKY_GRAD_1, LEAKY_GRAD_2, LEAKY_GRAD_3];
    let seeds = [1.5_f32, f32::INFINITY, f32::NAN, -0.0];
    let mut wrong = Vec::new();

    for (index, &slope_word) in SLOPES.iter().enumerate() {
        let slope = f32::from_bits(slope_word);
        let apply = |input: &Tensor| input.leaky_relu(slope).unwrap();
        let range = index * width..(index + 1) * width;

        wrong.extend(differences(
            &format!("leaky_relu slope {slope:?} value"),
            (&value_of(&apply, &values), &LEAKY_VALUE[range.clone()]),
            &Compare {
                inputs: &values,
                limit: 0,
                excused: &|_, _| false,
            },
        ));

        for (table, &seed) in gradients.iter().zip(&seeds) {
            wrong.extend(differences(
                &format!("leaky_relu slope {slope:?} seed {seed:?}"),
                (&gradient_of(&apply, &values, seed), &table[range.clone()]),
                &Compare {
                    inputs: &values,
                    limit: 0,
                    excused: &|_, _| false,
                },
            ));
        }
    }

    assert_none(&wrong);
}

/// Fifteen input classes (NaN payloads of both signs, infinities, both zeros, a subnormal, values
/// on and beyond the bounds) for fifteen bound pairs (ordered, reversed, equal, NaN, infinite,
/// signed-zero): values and gradients at four seeds match LibTorch.
#[test]
fn clamp_bound_classes_match_libtorch() {
    let inputs = floats(CLAMP_INPUTS);
    let width = inputs.len();
    let bounds = floats(CLAMP_BOUNDS);
    let gradients = [CLAMP_GRAD_0, CLAMP_GRAD_1, CLAMP_GRAD_2, CLAMP_GRAD_3];
    let seeds = [1.5_f32, f32::INFINITY, f32::NAN, -0.0];
    let mut wrong = Vec::new();

    for (index, pair) in bounds.chunks(2).enumerate() {
        let (min, max) = (pair[0], pair[1]);
        let apply = |input: &Tensor| input.clamp(min, max).unwrap();
        let range = index * width..(index + 1) * width;

        wrong.extend(differences(
            &format!("clamp [{min:?}, {max:?}] value"),
            (&value_of(&apply, &inputs), &CLAMP_VALUE[range.clone()]),
            &Compare {
                inputs: &inputs,
                limit: 0,
                excused: &|_, _| false,
            },
        ));

        for (table, &seed) in gradients.iter().zip(&seeds) {
            wrong.extend(differences(
                &format!("clamp [{min:?}, {max:?}] seed {seed:?}"),
                (&gradient_of(&apply, &inputs, seed), &table[range.clone()]),
                &Compare {
                    inputs: &inputs,
                    limit: 0,
                    excused: &|_, _| false,
                },
            ));
        }
    }

    assert_none(&wrong);
}
