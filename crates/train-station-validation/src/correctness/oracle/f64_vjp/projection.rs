//! Linear derivatives: independent dots for input, one chain over the rows for the weight,
//! exact partials for the bias reduction.

use super::{Accumulator, DoubleDouble, SlotTargets, WideOperand};

pub(super) fn targets(operands: &[WideOperand], seed: &[f64]) -> Option<Vec<SlotTargets>> {
    let [input, weight, rest @ ..] = operands else {
        return None;
    };

    if rest.len() > 1 || input.shape.is_empty() || !matches!(weight.shape.len(), 1 | 2) {
        return None;
    }

    let depth = *input.shape.last()?;
    let rows: usize = input.shape[..input.shape.len() - 1].iter().product();
    let columns = if weight.shape.len() == 1 {
        1
    } else {
        weight.shape[0]
    };

    if *weight.shape.last()? != depth || seed.len() != rows * columns {
        return None;
    }

    let mut input_gradient = Accumulator::new(input.values.len());
    let mut weight_gradient = Accumulator::new(weight.values.len());
    let mut bias_gradient = Accumulator::new(rest.first().map_or(0, |bias| bias.values.len()));

    for row in 0..rows {
        for k in 0..depth {
            let mut dot = DoubleDouble::zero();
            let mut magnitude = DoubleDouble::zero();

            for column in 0..columns {
                let cotangent = seed[row * columns + column];
                let value = weight.values[column * depth + k];
                dot = dot.add_product(cotangent, value);
                magnitude = magnitude.add_product(cotangent.abs(), value.abs());
                weight_gradient.add(
                    column * depth + k,
                    DoubleDouble::two_prod(cotangent, input.values[row * depth + k]),
                );
            }

            input_gradient.add_with_magnitude(row * depth + k, dot, magnitude, columns);
        }

        if let Some(bias) = rest.first() {
            for column in 0..columns {
                bias_gradient.add_exact(
                    if bias.shape.is_empty() { 0 } else { column },
                    seed[row * columns + column],
                );
            }
        }
    }

    let mut slots = vec![
        SlotTargets {
            targets: input_gradient.contraction_targets(columns as u64, false),
            narrow: false,
        },
        SlotTargets {
            targets: if rows > 1 {
                weight_gradient.chain_targets()
            } else {
                weight_gradient.targets(1, false)
            },
            narrow: false,
        },
    ];

    if !rest.is_empty() {
        slots.push(SlotTargets {
            targets: bias_gradient.targets(0, false),
            narrow: false,
        });
    }

    Some(slots)
}
