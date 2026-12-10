//! Independent seeded binary partials, accumulated before the declared reduction rounding.

use super::accumulator::Accumulator;
use super::{SlotTargets, WideOperand};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::{broadcast_shape, for_each_broadcast};

pub(super) fn targets(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
) -> Option<Vec<SlotTargets>> {
    if operands.len() != 2 || !super::all_finite(operands, seed) {
        return None;
    }

    let shapes = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect::<Vec<_>>();

    if broadcast_shape(&shapes).iter().product::<usize>() != seed.len() {
        return None;
    }

    let mut left_gradient = Accumulator::new(operands[0].values.len());
    let mut right_gradient = Accumulator::new(operands[1].values.len());

    for_each_broadcast(&shapes, |output, left, right| {
        let first = operands[0].values[left];
        let second = operands[1].values[right];
        let gradient = seed[output];

        if matches!(family, "maximum_f64" | "minimum_f64") {
            let maximum = family == "maximum_f64";
            let tie = first == second;
            let left_partial = if tie {
                gradient / 2.0
            } else if (maximum && first < second) || (!maximum && first > second) {
                0.0
            } else {
                gradient
            };
            let right_partial = if tie {
                gradient / 2.0
            } else if (maximum && first > second) || (!maximum && first < second) {
                0.0
            } else {
                gradient
            };

            left_gradient.add_exact(left, left_partial);
            right_gradient.add_exact(right, right_partial);
        } else if family == "atan2_f64" {
            let denominator = DoubleDouble::two_prod(first, first)
                .add(DoubleDouble::two_prod(second, second))
                .value();
            left_gradient.add(
                left,
                DoubleDouble::two_prod(gradient, second).div_f64(denominator),
            );
            right_gradient.add(
                right,
                DoubleDouble::two_prod(-gradient, first).div_f64(denominator),
            );
        } else {
            // The fixtures' moderate differences avoid overflow and keep the host exponential
            // uncertainty inside the existing 16-rounding transcendental bound.
            left_gradient.add(
                left,
                DoubleDouble::from_f64(gradient / (1.0 + (second - first).exp())),
            );
            right_gradient.add(
                right,
                DoubleDouble::from_f64(gradient / (1.0 + (first - second).exp())),
            );
        }
    });

    let roundings = if matches!(family, "maximum_f64" | "minimum_f64") {
        0
    } else {
        16
    };

    Some(vec![
        SlotTargets {
            targets: left_gradient.targets(roundings, false),
            narrow: false,
        },
        SlotTargets {
            targets: right_gradient.targets(roundings, false),
            narrow: false,
        },
    ])
}
