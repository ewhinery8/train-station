//! Host angle and independent double-double exponential-sum logarithm targets.

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::for_each_broadcast;

pub(super) fn targets(family: &str, operands: &[WideOperand]) -> Option<ForwardTargets> {
    if operands.len() != 2 {
        return None;
    }
    let shapes = operands
        .iter()
        .map(|operand| operand.shape.clone())
        .collect::<Vec<_>>();
    let mut targets = Vec::new();

    for_each_broadcast(&shapes, |_, left, right| {
        let left = operands[0].values[left];
        let right = operands[1].values[right];

        if matches!(family, "maximum_f64" | "minimum_f64") {
            let value = if left.is_nan() || right.is_nan() {
                f64::NAN
            } else if (family == "maximum_f64" && right > left)
                || (family == "minimum_f64" && right < left)
            {
                right
            } else {
                left
            };
            targets.push(if let Some(class) = non_finite(value) {
                Target::Class(class)
            } else {
                Target::Bits(value.to_bits())
            });
            return;
        }

        let (value, uncertainty) = if family == "atan2_f64" {
            (left.atan2(right), 0.0)
        } else {
            super::super::logaddexp_ref::logaddexp_certified(left, right)
        };

        // The declared native form adds log1p(+0): -0 plus that correction is +0.
        let value = if family == "logaddexp_f64"
            && value == 0.0
            && (left == f64::NEG_INFINITY || right == f64::NEG_INFINITY)
        {
            0.0
        } else {
            value
        };

        targets.push(if let Some(class) = non_finite(value) {
            Target::Class(class)
        } else if value == 0.0 {
            Target::Bits(value.to_bits())
        } else {
            Target::Bounded {
                exact: DoubleDouble::from_f64(value),
                abs_sum: value.abs().max(f64::MIN_POSITIVE) + uncertainty / (8.0 * f64::EPSILON),
                depth: super::ROOT_TRIG_DEPTH,
                f32_depth: 0,
            }
        });
    });

    Some(ForwardTargets {
        targets,
        narrow: false,
    })
}
