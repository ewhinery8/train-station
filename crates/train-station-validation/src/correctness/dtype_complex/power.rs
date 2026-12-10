//! Complex `pow` and `pow_scalar` fixtures.
//!
//! Tensor power is `exp(exponent * log(base))`. A real scalar exponent keeps ATen's special
//! cases (0, 1, ±0.5, ±1, 2, 3, −2) and otherwise uses the same formula. `0^0` on two complex
//! tensors is NaN+NaN and is not compared with LibTorch: that value is derived from glibc
//! `cpow` and has not been probed. Gradients follow `pow_backward`: the base gradient is zero
//! where the exponent is zero, and the exponent gradient is zero where the base is zero and the
//! exponent is real and non-negative.

use super::{Pair, Scenario, encode, input};
use crate::Fixture;
use crate::correctness::dtype_complex::builders::product;

pub(super) const FAMILIES: &[&str] = &["pow", "pow_scalar"];

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let samples = match family {
        "pow" => tensor_samples(),
        "pow_scalar" => scalar_samples(),
        _ => return Vec::new(),
    };

    let mut rows = Vec::new();
    for narrow in [true, false] {
        for sample in &samples {
            rows.push(scenario(narrow, sample));
        }
    }
    rows
}

struct Sample {
    name: &'static str,
    bases: Vec<Pair>,
    exponents: Vec<Pair>,
    scalar: Option<f64>,
    offset: bool,
}

fn tensor_samples() -> Vec<Sample> {
    let squares = vec![
        (1.0, 0.0),
        (2.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (3.0, -1.0),
        (0.0, 0.0),
        (4.0, 0.0),
    ];

    vec![
        Sample {
            name: "squares",
            bases: squares.clone(),
            exponents: vec![(2.0, 0.0); squares.len()],
            scalar: None,
            offset: false,
        },
        Sample {
            name: "zero_to_zero",
            bases: vec![(0.0, 0.0)],
            exponents: vec![(0.0, 0.0)],
            scalar: None,
            offset: false,
        },
        Sample {
            name: "zero_base",
            bases: vec![(0.0, 0.0), (2.0, 0.0)],
            exponents: vec![(2.0, 0.0), (3.0, 0.0)],
            scalar: None,
            offset: false,
        },
        Sample {
            name: "empty",
            bases: Vec::new(),
            exponents: Vec::new(),
            scalar: None,
            offset: false,
        },
        Sample {
            name: "offset_squares",
            bases: vec![(1.0, 1.0), (2.0, 0.0), (0.0, 1.0)],
            exponents: vec![(2.0, 0.0); 3],
            scalar: None,
            offset: true,
        },
    ]
}

fn scalar_samples() -> Vec<Sample> {
    let mut samples = Vec::new();
    for (name, exponent, bases) in [
        ("exponent_zero", 0.0, vec![(0.0, 0.0), (2.0, 1.0)]),
        (
            "exponent_two",
            2.0,
            vec![(2.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
        ),
        ("exponent_half", 0.5, vec![(4.0, 0.0)]),
        ("exponent_reciprocal", -1.0, vec![(2.0, 0.0)]),
        ("exponent_neg_two", -2.0, vec![(2.0, 0.0)]),
        ("exponent_three_halves", 1.5, vec![(4.0, 0.0)]),
    ] {
        samples.push(Sample {
            name,
            bases,
            exponents: Vec::new(),
            scalar: Some(exponent),
            offset: false,
        });
    }

    samples.push(Sample {
        name: "empty",
        bases: Vec::new(),
        exponents: Vec::new(),
        scalar: Some(2.0),
        offset: false,
    });

    samples
}

fn scenario(narrow: bool, sample: &Sample) -> Scenario {
    let count = sample.bases.len();
    let shape = vec![count];
    let scalar = sample.scalar;

    let outputs: Vec<Pair> = sample
        .bases
        .iter()
        .enumerate()
        .map(|(index, base)| match scalar {
            Some(exponent) => scalar_power(*base, exponent),
            None => cpow(*base, sample.exponents[index]),
        })
        .collect();

    let seeds = seeds(count);
    let mut base_gradient: Vec<Pair> = sample
        .bases
        .iter()
        .enumerate()
        .map(|(index, base)| match scalar {
            Some(exponent) => scalar_base_gradient(*base, exponent, seeds[index]),
            None => base_gradient(*base, sample.exponents[index], seeds[index]),
        })
        .collect();

    let (base_input, base_tensor) = input("base", &sample.bases, &shape, narrow, sample.offset);
    let mut bases = vec![base_input];
    let mut tensors = vec![base_tensor];
    let mut gradients = Vec::new();

    if sample.offset {
        base_gradient.insert(0, (0.0, 0.0));
        gradients.push(encode(&base_gradient, &[count + 1], narrow));
    } else {
        gradients.push(encode(&base_gradient, &shape, narrow));
    }

    if scalar.is_none() {
        let exponent_gradient: Vec<Pair> = sample
            .bases
            .iter()
            .enumerate()
            .map(|(index, base)| exponent_gradient(*base, sample.exponents[index], seeds[index]))
            .collect();
        let (exponent_input, exponent_tensor) =
            input("exponent", &sample.exponents, &shape, narrow, false);
        bases.push(exponent_input);
        tensors.push(exponent_tensor);
        gradients.push(encode(&exponent_gradient, &shape, narrow));
    }

    Scenario {
        name: format!(
            "complex_{}_{}",
            if narrow { "c64" } else { "c128" },
            sample.name
        ),
        fixture: Fixture::new(bases, tensors),
        output: encode(&outputs, &shape, narrow),
        gradients,
        seed: encode(&seeds, &shape, narrow),
        attributes: scalar
            .map(|exponent| exponent.to_le_bytes().to_vec())
            .unwrap_or_default(),
        narrow,
    }
}

fn seeds(count: usize) -> Vec<Pair> {
    let pattern = [(0.5, -0.25), (-1.0, 0.5), (0.25, 0.75)];
    (0..count)
        .map(|index| pattern[index % pattern.len()])
        .collect()
}

fn cpow(base: Pair, exponent: Pair) -> Pair {
    if base == (0.0, 0.0) && exponent == (0.0, 0.0) {
        return (f64::NAN, f64::NAN);
    }

    if let Some(steps) = small_nonnegative_integer(exponent) {
        return integer_power(base, steps);
    }

    let logarithm = clog(base);
    cexp(product(exponent, logarithm))
}

fn scalar_power(base: Pair, exponent: f64) -> Pair {
    if exponent == 0.0 {
        (1.0, 0.0)
    } else if exponent == 1.0 {
        base
    } else if exponent == 0.5 {
        real_sqrt(base)
    } else if exponent == -0.5 {
        reciprocal(real_sqrt(base))
    } else if exponent == -1.0 {
        reciprocal(base)
    } else if exponent == 2.0 {
        product(base, base)
    } else if exponent == 3.0 {
        product(product(base, base), base)
    } else if exponent == -2.0 {
        reciprocal(product(base, base))
    } else {
        cpow(base, (exponent, 0.0))
    }
}

fn base_gradient(base: Pair, exponent: Pair, seed: Pair) -> Pair {
    if exponent == (0.0, 0.0) {
        return (0.0, 0.0);
    }

    let decremented = (exponent.0 - 1.0, exponent.1);
    let factor = product(exponent, cpow(base, decremented));
    product(seed, conjugate(factor))
}

fn exponent_gradient(base: Pair, exponent: Pair, seed: Pair) -> Pair {
    if base == (0.0, 0.0) && exponent.1 == 0.0 && exponent.0 >= 0.0 {
        return (0.0, 0.0);
    }

    let factor = product(cpow(base, exponent), clog(base));
    product(seed, conjugate(factor))
}

fn scalar_base_gradient(base: Pair, exponent: f64, seed: Pair) -> Pair {
    if exponent == 0.0 {
        return (0.0, 0.0);
    }

    let factor = product((exponent, 0.0), scalar_power(base, exponent - 1.0));
    product(seed, conjugate(factor))
}

fn integer_power(base: Pair, exponent: u32) -> Pair {
    let mut result = (1.0, 0.0);
    let mut remaining = exponent;

    while remaining > 0 {
        result = product(result, base);
        remaining -= 1;
    }

    result
}

/// `0` through `7` with a zero imaginary part, counted without a float-to-int cast.
fn small_nonnegative_integer(exponent: Pair) -> Option<u32> {
    if exponent.1 != 0.0 || exponent.0 < 0.0 || exponent.0 >= 8.0 || exponent.0.fract() != 0.0 {
        return None;
    }

    let mut steps = 0u32;
    let mut remainder = exponent.0;

    while remainder > 0.0 {
        steps += 1;
        remainder -= 1.0;
    }

    Some(steps)
}

fn clog(value: Pair) -> Pair {
    (value.0.hypot(value.1).ln(), value.1.atan2(value.0))
}

fn cexp(value: Pair) -> Pair {
    let magnitude = value.0.exp();
    (magnitude * value.1.cos(), magnitude * value.1.sin())
}

fn conjugate(value: Pair) -> Pair {
    (value.0, -value.1)
}

fn reciprocal(value: Pair) -> Pair {
    let norm = value.0 * value.0 + value.1 * value.1;
    (value.0 / norm, -value.1 / norm)
}

fn real_sqrt(value: Pair) -> Pair {
    (value.0.sqrt(), 0.0)
}
