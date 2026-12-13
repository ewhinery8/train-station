//! Half power expectations from host F64 arithmetic and the independent mathematical codec.
//!
//! Tensor adjoints round at the ATen primitive boundaries. Scalar powers convert the exponent
//! through F32 to half; derivative multiplication retains the original scalar in F32.

use super::{Fixture, Scenario, decode, encode, operand, packed, sum};
use crate::correctness::{
    CheckStatus, ComparisonOutcome, ComparisonPolicy, compare_structure, compare_values,
};
use crate::worker::EncodedTensor;

fn rounded(value: f64, brain: bool) -> f64 {
    decode(encode(value, brain), brain)
}

fn power(base: f64, exponent: f64, scalar: bool, brain: bool) -> f64 {
    let converted = rounded(
        if scalar {
            f64::from(exponent as f32)
        } else {
            exponent
        },
        brain,
    );

    let value = if scalar && brain {
        match exponent {
            0.5 => base.sqrt(),
            -0.5 => 1.0 / base.sqrt(),
            -1.0 => 1.0 / base,
            _ => match converted {
                2.0 => base * base,
                3.0 => rounded(base * base, brain) * base,
                -2.0 => 1.0 / rounded(base * base, brain),
                _ => base.powf(converted),
            },
        }
    } else {
        base.powf(converted)
    };

    rounded(f64::from(value as f32), brain)
}

fn gradient(base: f64, exponent: f64, seed: f64, scalar: bool, brain: bool) -> [f32; 2] {
    let adjusted = if scalar {
        exponent - 1.0
    } else {
        rounded(exponent - 1.0, brain)
    };

    let base_gradient = if exponent == 0.0 {
        0.0
    } else {
        let multiplier = if scalar {
            exponent as f32
        } else {
            rounded(exponent, brain) as f32
        };
        let powered = power(base, adjusted, scalar, brain) as f32;
        let factor = rounded(f64::from(multiplier * powered), brain);

        rounded(seed * factor, brain)
    };

    let exponent_gradient = if base == 0.0 && exponent >= 0.0 {
        rounded(seed * 0.0, brain)
    } else {
        let logarithm = rounded(f64::from(base.ln() as f32), brain);
        let factor = rounded(power(base, exponent, false, brain) * logarithm, brain);

        rounded(seed * factor, brain)
    };

    [base_gradient as f32, exponent_gradient as f32]
}

fn row(
    name: &str,
    brain: bool,
    bases: &[f32],
    exponents: &[f32],
    scalar: Option<f64>,
    offset: bool,
) -> Scenario {
    let count = bases.len();
    let offset = offset && count != 0;
    let shape = [count];

    let bases: Vec<_> = bases
        .iter()
        .map(|&value| rounded(f64::from(value), brain) as f32)
        .collect();
    let seeds: Vec<_> = (0..count)
        .map(|index| [-2.0, -0.5, 0.25, 1.0, 2.0, -1.0, 0.5, -0.25][index % 8])
        .collect();

    let (base, tensor) = operand("base", &bases, &shape, (brain, offset));
    let mut storage = vec![base];
    let mut tensors = vec![tensor];
    let mut outputs = Vec::with_capacity(count);
    let mut base_gradient = Vec::with_capacity(count + usize::from(offset));
    let mut exponent_gradient = Vec::with_capacity(count);

    if offset {
        base_gradient.push(0.0);
    }

    for (index, &base) in bases.iter().enumerate() {
        let exponent = scalar.unwrap_or_else(|| rounded(f64::from(exponents[index]), brain));
        outputs.push(power(f64::from(base), exponent, scalar.is_some(), brain) as f32);

        let [left, right] = gradient(
            f64::from(base),
            exponent,
            f64::from(seeds[index]),
            scalar.is_some(),
            brain,
        );
        base_gradient.push(left);
        exponent_gradient.push(right);
    }

    let mut gradients = vec![packed(&base_gradient, &[base_gradient.len()], brain, false)];
    if scalar.is_none() {
        let (base, tensor) = operand("exponent", exponents, &shape, (brain, false));
        storage.push(base);
        tensors.push(tensor);
        gradients.push(packed(&exponent_gradient, &shape, brain, false));
    }

    Scenario {
        name: format!("half_{}_power_{name}", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(storage, tensors),
        output: packed(&outputs, &shape, brain, false),
        gradients,
        attributes: scalar.map_or_else(Vec::new, |value| value.to_le_bytes().to_vec()),
        seed: seeds,
        brain,
    }
}

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let scalar = family == "pow_scalar";
    let mut rows = Vec::new();

    for count in [0, 1, 33, 1025] {
        let bases: Vec<_> = (0..count)
            .map(|index| [1.0, 2.0, 4.0, 0.25, 0.5, 1.5, 3.0][index % 7])
            .collect();
        let exponents: Vec<_> = (0..count)
            .map(|index| [0.0, 1.0, 2.0, 0.5, -1.0, 3.0, -2.0][index % 7])
            .collect();
        rows.push(row(
            &format!("offset_n{count}"),
            brain,
            &bases,
            &exponents,
            scalar.then_some(2.0),
            true,
        ));
    }

    let subnormal = decode(1, brain) as f32;
    let bases = [
        0.0,
        -0.0,
        -2.0,
        -2.0,
        1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        subnormal,
        -subnormal,
        f32::NAN,
        4.0,
        0.5,
        1000.0,
        2.0,
        1.0,
        0.0,
        -0.0,
        1.25,
    ];
    let exponents = [
        0.0,
        3.0,
        3.0,
        0.5,
        f32::NAN,
        -1.0,
        3.0,
        1.0,
        2.0,
        0.0,
        0.5,
        -1.0,
        3.0,
        16.0,
        f32::INFINITY,
        -1.0,
        -3.0,
        2.0,
    ];

    if scalar {
        for (name, exponent) in [
            ("zero", 0.0),
            ("square", 2.0),
            ("cube", 3.0),
            ("root", 0.5),
            ("inverse", -1.0),
            ("inverse_square", -2.0),
            ("inverse_root", -0.5),
            ("rounded_root", 0.5001),
            ("fractional", 1.3),
            ("near_one", 1.0001),
            ("near_one_above", 1.001),
            ("rounded_square_f16", 2.0008),
            ("rounded_square_bf16", 2.0064),
            (
                "double_round_f16",
                1.0 + 2.0f64.powi(-11) + 2.0f64.powi(-40),
            ),
            (
                "double_round_bf16",
                1.0 + 2.0f64.powi(-8) + 2.0f64.powi(-40),
            ),
            (
                "adjusted_midpoint_f16",
                2.0 + 2.0f64.powi(-11) + 2.0f64.powi(-40),
            ),
            (
                "adjusted_midpoint_bf16",
                2.0 + 2.0f64.powi(-8) + 2.0f64.powi(-40),
            ),
        ] {
            rows.push(row(name, brain, &bases, &[], Some(exponent), false));
        }
    } else {
        rows.push(row("classes", brain, &bases, &exponents, None, false));
        rows.push(broadcast(brain));
    }

    rows
}

fn broadcast(brain: bool) -> Scenario {
    let bases = [1.0, 4.0];
    let exponents = [2.0, 3.0];
    let seeds = [0.5, -2.0, 1.5, -0.25];
    let (base, base_tensor) = operand("base", &bases, &[2, 1], (brain, false));
    let (exponent, exponent_tensor) = operand("exponent", &exponents, &[1, 2], (brain, false));

    let gradients: Vec<_> = (0..4)
        .map(|index| {
            gradient(
                f64::from(bases[index / 2]),
                f64::from(exponents[index % 2]),
                f64::from(seeds[index]),
                false,
                brain,
            )
        })
        .collect();
    let base_gradient = [
        sum(&[gradients[0][0], gradients[1][0]]),
        sum(&[gradients[2][0], gradients[3][0]]),
    ];
    let exponent_gradient = [
        sum(&[gradients[0][1], gradients[2][1]]),
        sum(&[gradients[1][1], gradients[3][1]]),
    ];

    Scenario {
        name: format!(
            "half_{}_power_broadcast",
            if brain { "bf16" } else { "f16" }
        ),
        fixture: Fixture::new(vec![base, exponent], vec![base_tensor, exponent_tensor]),
        output: packed(&[1.0, 1.0, 16.0, 64.0], &[2, 2], brain, false),
        gradients: vec![
            packed(&base_gradient, &[2, 1], brain, false),
            packed(&exponent_gradient, &[1, 2], brain, false),
        ],
        attributes: vec![],
        seed: seeds.to_vec(),
        brain,
    }
}

#[cfg(test)]
pub(super) fn team_scenario(family: &str, brain: bool) -> Scenario {
    let count = (1 << 16) + 1;
    let bases: Vec<_> = (0..count).map(|index| [1.0, 2.0, 4.0][index % 3]).collect();
    let exponents = vec![3.0; count];

    row(
        "team_tail",
        brain,
        &bases,
        &exponents,
        (family == "pow_scalar").then_some(3.0),
        true,
    )
}

/// Finite values, signed zeros and infinities remain exact; NaN payload and sign are immaterial.
pub(in crate::correctness) fn compare(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    brain: bool,
) -> ComparisonOutcome {
    let structure = compare_structure(actual, expected);

    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let canonical = |tensors: &[EncodedTensor]| {
        tensors
            .iter()
            .map(|tensor| {
                let bytes = tensor.bytes().as_chunks::<2>().0.iter().flat_map(|bytes| {
                    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                    let bits = if decode(bits, brain).is_nan() {
                        encode(f64::NAN, brain)
                    } else {
                        bits
                    };
                    bits.to_le_bytes()
                });
                EncodedTensor::new(tensor.shape().to_vec(), bytes.collect())
            })
            .collect::<Vec<_>>()
    };

    compare_values(
        &canonical(actual),
        &canonical(expected),
        ComparisonPolicy::I64,
    )
}
