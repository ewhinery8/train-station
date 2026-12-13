//! Half binary transcendental rows, evaluated in wider arithmetic before one encoding.

use super::{Fixture, Scenario, decode, encode, operand, packed};

fn row(family: &str, brain: bool, name: &str, inputs: (&[f32], &[f32])) -> Scenario {
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
    let left = inputs.0.iter().copied().map(rounded).collect::<Vec<_>>();
    let right = inputs.1.iter().copied().map(rounded).collect::<Vec<_>>();
    let count = left.len();
    let seed = (0..count)
        .map(|index| [-2.0, -0.5, 0.25, 1.0, 2.0][index % 5])
        .collect::<Vec<_>>();
    let shape = [count];
    let offset = name.starts_with("offset") && count != 0;
    let (left_base, left_tensor) = operand("left", &left, &shape, (brain, offset));
    let (right_base, right_tensor) = operand("right", &right, &shape, (brain, false));

    let mut output = Vec::new();
    let mut left_gradient = Vec::new();
    if offset {
        left_gradient.push(0.0);
    }
    let mut right_gradient = Vec::new();

    for ((&left, &right), &seed) in left.iter().zip(&right).zip(&seed) {
        if matches!(family, "maximum" | "minimum") {
            let maximum = family == "maximum";
            let value = if left.is_nan() || right.is_nan() {
                f32::NAN
            } else if (maximum && right > left) || (!maximum && right < left) {
                right
            } else {
                left
            };

            output.push(value);
            let tie = left == right;
            left_gradient.push(if tie {
                seed / 2.0
            } else if (maximum && left < right) || (!maximum && left > right) {
                0.0
            } else {
                seed
            });
            right_gradient.push(if tie {
                seed / 2.0
            } else if (maximum && left > right) || (!maximum && left < right) {
                0.0
            } else {
                seed
            });
        } else if family == "atan2" {
            output.push(f64::from(left).atan2(f64::from(right)) as f32);
            let denominator = left * left + right * right;
            let reciprocal = if denominator == 0.0 {
                0.0
            } else {
                denominator.recip()
            };
            left_gradient.push((seed * right) * reciprocal);
            right_gradient.push((seed * -left) * reciprocal);
        } else {
            let value =
                crate::correctness::oracle::logaddexp_certified(f64::from(left), f64::from(right))
                    .0;
            let value = if value == 0.0 && (left == f32::NEG_INFINITY || right == f32::NEG_INFINITY)
            {
                0.0
            } else {
                value
            };
            output.push(value as f32);
            left_gradient.push(
                (f64::from(seed) / (1.0 + (f64::from(right) - f64::from(left)).exp())) as f32,
            );
            right_gradient.push(
                (f64::from(seed) / (1.0 + (f64::from(left) - f64::from(right)).exp())) as f32,
            );
        }
    }

    Scenario {
        name: format!(
            "half_{}_pointwise_{name}",
            if brain { "bf16" } else { "f16" }
        ),
        fixture: Fixture::new(vec![left_base, right_base], vec![left_tensor, right_tensor]),
        output: packed(&output, &shape, brain, false),
        gradients: vec![
            packed(&left_gradient, &[left_gradient.len()], brain, false),
            packed(&right_gradient, &shape, brain, false),
        ],
        attributes: Vec::new(),
        seed,
        brain,
    }
}

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let mut rows = Vec::new();
    if matches!(family, "maximum" | "minimum") {
        let tiny = decode(1, brain) as f32;
        rows.push(row(
            family,
            brain,
            "extremum_tie_unordered_subnormal",
            (
                &[-0.0, 0.0, 1.0, 2.0, f32::NAN, 1.0, tiny, -tiny],
                &[0.0, -0.0, 1.0, 1.0, 1.0, f32::NAN, -tiny, tiny],
            ),
        ));
    }

    for count in [0, 1, 17, 33, 1025, 131_075] {
        let left = (0..count)
            .map(|index| [0.25, 0.5, 1.0, 2.0, 4.0][index % 5])
            .collect::<Vec<_>>();
        let right = if family == "atan2" {
            left.iter().map(|value| value * 2.0).collect()
        } else {
            left.clone()
        };
        rows.push(row(
            family,
            brain,
            &format!("offset_tail_{count}"),
            (&left, &right),
        ));
    }

    rows.push(row(
        family,
        brain,
        "signed_zero_nan_inf",
        (
            &[
                0.0,
                -0.0,
                0.0,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ],
            &[1.0, 1.0, -1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, 1.0],
        ),
    ));
    rows.push(row(
        family,
        brain,
        "unequal_subnormal_extreme",
        (
            &[0.0, -1.0, 3.0, -20.0, 20.0, 2.0f32.powi(-24), -0.5],
            &[0.0, 2.0, -4.0, 20.0, -20.0, 1.0, -1.0],
        ),
    ));

    if family == "logaddexp" {
        rows.push(row(
            family,
            brain,
            "zero_infinite",
            (
                &[-0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
                &[f32::NEG_INFINITY, f32::NEG_INFINITY, -0.0, 0.0],
            ),
        ));
    }

    rows
}
