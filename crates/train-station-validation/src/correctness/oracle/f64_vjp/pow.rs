//! Seeded real-power derivatives independent of the candidate and native staged arithmetic.

use super::accumulator::Accumulator;
use super::{SlotTargets, WideOperand};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::for_each_broadcast;
use crate::correctness::oracle::f64_targets::pow::{enclosure, scalar_exponent};
use crate::correctness::oracle::pow_base_model::real_log;

pub(super) fn targets(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    if seed.iter().any(|value| !value.is_finite())
        || operands
            .iter()
            .flat_map(|input| &input.values)
            .any(|value| !value.is_finite())
        || operands.first()?.values.iter().any(|value| *value <= 0.0)
    {
        return None;
    }

    let mut base = Accumulator::new(operands[0].values.len());
    if family == "pow_scalar_f64" && operands.len() == 1 && seed.len() == operands[0].values.len() {
        let exponent = scalar_exponent(attributes)?;

        if !exponent.is_finite() {
            return None;
        }

        for (index, (&input, &gradient)) in operands[0].values.iter().zip(seed).enumerate() {
            if exponent == 0.0 {
                base.add_exact(index, 0.0);
            } else {
                let power = enclosure(input, exponent - 1.0, true)[0];
                base.add(
                    index,
                    DoubleDouble::two_prod(exponent, power).scale(gradient),
                );
            }
        }
        return Some(vec![SlotTargets {
            targets: base.targets(16, false),
            narrow: false,
        }]);
    }

    if family != "pow_f64" || operands.len() != 2 {
        return None;
    }

    let shapes = operands
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let count: usize = super::super::eval_broadcast::broadcast_shape(&shapes)
        .iter()
        .product();

    if count != seed.len() {
        return None;
    }

    let mut exponent = Accumulator::new(operands[1].values.len());
    for_each_broadcast(&shapes, |output, left, right| {
        let input = operands[0].values[left];
        let power = operands[1].values[right];
        if power == 0.0 {
            base.add_exact(left, 0.0);
        } else {
            let partial = enclosure(input, power - 1.0, false)[0];
            base.add(
                left,
                DoubleDouble::two_prod(power, partial).scale(seed[output]),
            );
        }

        let result = enclosure(input, power, false)[0];
        exponent.add(right, real_log(input).scale(result).scale(seed[output]));
    });

    // The independent enclosure radius plus log-series error, two products and
    // the canonical broadcast reduction are all included in these depth bounds.
    Some(vec![
        SlotTargets {
            targets: base.targets(16, false),
            narrow: false,
        },
        SlotTargets {
            targets: exponent.targets(16, false),
            narrow: false,
        },
    ])
}
