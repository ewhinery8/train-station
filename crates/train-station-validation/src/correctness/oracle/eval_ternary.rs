//! Independent F64 formulas for the seed contracts' default integer coefficient `value=1`.
//! Three operands broadcast independently; each VJP accumulates back to its own input shape.

use crate::correctness::oracle::eval::{OracleValues, exact};
use crate::correctness::oracle::eval_broadcast::{broadcast_offset, broadcast_shape};

fn shape(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> Option<Vec<usize>> {
    if inputs.len() != 3 || shapes.len() != 3 {
        return None;
    }
    let output = broadcast_shape(shapes);

    for (input, shape) in inputs.iter().zip(shapes) {
        if input.len() != shape.iter().product::<usize>() {
            return None;
        }
        let padding = output.len() - shape.len();
        if shape
            .iter()
            .enumerate()
            .any(|(axis, extent)| *extent != 1 && *extent != output[padding + axis])
        {
            return None;
        }
    }

    Some(output)
}

pub(super) fn forward(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
) -> Option<OracleValues> {
    let output = shape(inputs, shapes)?;
    let count: usize = output.iter().product();
    let mut values = Vec::with_capacity(count);

    for index in 0..count {
        let left = inputs[0][broadcast_offset(&shapes[0], &output, index)];
        let first = inputs[1][broadcast_offset(&shapes[1], &output, index)];
        let second = inputs[2][broadcast_offset(&shapes[2], &output, index)];
        values.push(match family {
            "addcmul" => left + first * second,
            "addcdiv" => left + first / second,
            _ => return None,
        });
    }

    Some(exact(values, "default_value_ternary_f32_inputs_in_f64"))
}

pub(super) fn vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let output = shape(inputs, shapes)?;
    let count: usize = output.iter().product();

    if seed.len() != count {
        return None;
    }

    let mut gradients: Vec<Vec<f64>> = inputs.iter().map(|input| vec![0.0; input.len()]).collect();
    let mut seen: Vec<Vec<bool>> = inputs
        .iter()
        .map(|input| vec![false; input.len()])
        .collect();

    for (index, &gradient) in seed.iter().enumerate() {
        let offsets = [
            broadcast_offset(&shapes[0], &output, index),
            broadcast_offset(&shapes[1], &output, index),
            broadcast_offset(&shapes[2], &output, index),
        ];
        let first = inputs[1][offsets[1]];
        let second = inputs[2][offsets[2]];

        let values = match family {
            "addcmul" => [gradient, gradient * second, gradient * first],
            "addcdiv" => [
                gradient,
                gradient / second,
                -gradient * first / (second * second),
            ],
            _ => return None,
        };

        for slot in 0..3 {
            let offset = offsets[slot];
            if seen[slot][offset] {
                gradients[slot][offset] += values[slot];
            } else {
                gradients[slot][offset] = values[slot];
                seen[slot][offset] = true;
            }
        }
    }

    Some(gradients)
}

#[cfg(test)]
mod tests;
