//! Independent staged half layer-norm derivative with outward IEEE enclosures.

use super::{Evaluation, WideOperand, moments};
use crate::contract::NormalizationWords;
use crate::correctness::oracle::training_interval::Interval;
use crate::correctness::oracle::training_statistics::sum_f32;

fn half_interval(value: Interval, brain: bool) -> Interval {
    let narrow = |value| {
        crate::correctness::dtype_half::decode(
            crate::correctness::dtype_half::encode(value, brain),
            brain,
        )
    };
    Interval {
        lo: narrow(value.lo),
        hi: narrow(value.hi),
    }
}

fn statistics(values: &[f64], epsilon: f64, brain: bool) -> (Interval, Interval) {
    let state = moments(values, true);
    let mean = half_interval(state.mean, brain);
    let variance = state
        .centered
        .div(Interval::point(values.len() as f64))
        .f32();
    let inverse = half_interval(
        Interval::point(1.0)
            .div(
                variance
                    .add(Interval::point(epsilon).f32())
                    .f32()
                    .sqrt()
                    .f32(),
            )
            .f32(),
        brain,
    );

    (mean, inverse)
}

fn coefficients(
    terms: (&[Interval], &[Interval]),
    statistics: (Interval, Interval),
    scale: Interval,
) -> (Interval, Interval) {
    let (mean, inverse) = statistics;
    let total = sum_f32(terms.0);
    let correction = total
        .mul(mean)
        .f32()
        .sub(sum_f32(terms.1))
        .f32()
        .mul(inverse)
        .f32()
        .mul(inverse)
        .f32()
        .mul(inverse)
        .f32()
        .mul(scale)
        .f32();
    let constant = Interval::point(-1.0)
        .mul(correction)
        .f32()
        .mul(mean)
        .f32()
        .sub(total.mul(inverse).f32().mul(scale).f32())
        .f32();

    (correction, constant)
}

/// The half layer-norm adjoint's saved-statistic and parameter-store boundaries.
pub(crate) fn evaluate(
    operands: &[WideOperand],
    (attributes, seed): (&[u8], &[f64]),
    brain: bool,
) -> Option<Evaluation> {
    let mut result = super::evaluate("layer_norm", operands, (attributes, Some(seed)), true)?;
    let words = NormalizationWords::decode(attributes).ok()?.0;
    let input = &operands[0];
    let rank = words[0] as usize;
    let extent: usize = input.shape[input.shape.len() - rank..].iter().product();

    if extent == 0 {
        return Some(result);
    }

    let weight = words[1] & 1 != 0;
    let bias = words[1] & 2 != 0;
    let mut parameters: Vec<Vec<Vec<Interval>>> = operands
        .iter()
        .skip(1)
        .map(|_| (0..extent).map(|_| Vec::new()).collect())
        .collect();
    let scale = Interval::point(1.0)
        .div(Interval::point(extent as f64))
        .f32();

    for (row, values) in input.values.chunks(extent).enumerate() {
        let (mean, inverse) = statistics(values, f64::from_bits(words[2]), brain);
        let incoming: Vec<_> = seed[row * extent..(row + 1) * extent]
            .iter()
            .map(|&value| Interval::point(value))
            .collect();
        let weights: Vec<_> = (0..extent)
            .map(|column| {
                Interval::point(if weight {
                    operands[1].values[column]
                } else {
                    1.0
                })
            })
            .collect();
        let terms: Vec<_> = incoming
            .iter()
            .zip(&weights)
            .map(|(&seed, &weight)| seed.mul(weight).f32())
            .collect();
        let products: Vec<_> = incoming
            .iter()
            .zip(values)
            .zip(&weights)
            .map(|((&seed, &input), &weight)| {
                seed.mul(Interval::point(input)).f32().mul(weight).f32()
            })
            .collect();
        let (correction, constant) = coefficients((&terms, &products), (mean, inverse), scale);

        for column in 0..extent {
            let input = Interval::point(values[column]);
            result.gradients[0][row * extent + column] = inverse
                .mul(incoming[column])
                .f32()
                .mul(weights[column])
                .f32()
                .add(correction.mul(input).f32())
                .f32()
                .add(constant)
                .f32();

            if weight {
                let shift = Interval::point(-1.0).mul(inverse).f32().mul(mean).f32();
                let unit = inverse.mul(input).f32().add(shift).f32();
                parameters[0][column].push(half_interval(incoming[column].mul(unit).f32(), brain));
            }
            if bias {
                parameters[usize::from(weight)][column].push(incoming[column]);
            }
        }
    }

    for (slot, columns) in parameters.iter().enumerate() {
        for (column, terms) in columns.iter().enumerate() {
            result.gradients[slot + 1][column] = sum_f32(terms);
        }
    }

    Some(result)
}
