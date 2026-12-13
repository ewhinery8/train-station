//! DD row normalization and saved-output seeded derivatives, independent of lane kernels.

use train_station::{ReduceOptions, canonical_sum_depth_f64};

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::pow_base_model::real_log;

fn options(attributes: &[u8], rank: usize) -> Option<ReduceOptions> {
    let axis = i64::from_le_bytes(attributes.try_into().ok()?);
    let axis = isize::try_from(axis).ok()?;

    if rank == 0 {
        return matches!(axis, -1 | 0).then(|| ReduceOptions::new([], false));
    }

    (axis >= -(rank as isize) && axis < rank as isize).then(|| ReduceOptions::new([axis], false))
}

fn target(value: DoubleDouble, error: f64) -> Target {
    // Keep the scaled envelope representable for logits near binary64's maximum.
    let depth = 256;

    non_finite(value.value()).map_or_else(
        || Target::Bounded {
            exact: value,
            abs_sum: ((error + 64.0 * f64::from_bits(1)) / gamma_f64(depth).unwrap()).next_up(),
            depth,
            f32_depth: 0,
        },
        Target::Class,
    )
}

fn row(lane: &[f64], logarithmic: bool) -> Vec<(DoubleDouble, f64)> {
    let maximum = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if maximum.is_infinite() || lane.iter().any(|value| value.is_nan()) {
        return vec![(DoubleDouble::from_f64(f64::NAN), 0.0); lane.len()];
    }

    let exponentials: Vec<_> = lane
        .iter()
        .map(|&value| {
            if value - maximum < -745.0 {
                DoubleDouble::zero()
            } else {
                super::logsumexp::exponential(DoubleDouble::two_sum(value, -maximum))
            }
        })
        .collect();

    let total = exponentials
        .iter()
        .fold(DoubleDouble::zero(), |sum, &value| sum.add(value));

    let rounded = total.value();
    let logarithm =
        real_log(rounded).add(total.sub(DoubleDouble::from_f64(rounded)).div_f64(rounded));

    // The shared DD exponential reduces |argument| to <= 1/32: its degree-24
    // Taylor remainder is < 2^-208, with at most 15 squarings above -745.
    // DD sum/log uncertainty is below the extra 64 binary64-rounding allowance;
    // the canonical-depth term covers candidate sums and the 64-subnormal-step
    // floor in target covers the -745 cutoff and gradual underflow.
    let gamma = gamma_f64(canonical_sum_depth_f64(lane.len()) + 64).unwrap();

    lane.iter()
        .zip(exponentials)
        .map(|(&value, exponential)| {
            if logarithmic {
                if value == f64::NEG_INFINITY || !(value - maximum).is_finite() {
                    return (DoubleDouble::from_f64(f64::NEG_INFINITY), 0.0);
                }

                let shifted = DoubleDouble::two_sum(value, -maximum);
                (
                    shifted.sub(logarithm),
                    gamma * (shifted.value().abs() + logarithm.value().abs() + 1.0),
                )
            } else {
                let quotient = exponential.div_f64(rounded);
                let probability =
                    quotient.add(exponential.sub(quotient.mul(total)).div_f64(rounded));
                let shift = value - maximum;
                let argument_scale = if shift.is_finite() {
                    shift.abs() + 1.0
                } else {
                    1.0
                };

                (
                    probability,
                    gamma * probability.value().abs() * argument_scale,
                )
            }
        })
        .collect()
}

pub(crate) fn forward(
    family: &str,
    operands: &[WideOperand],
    attributes: &[u8],
) -> Option<ForwardTargets> {
    let [operand] = operands else {
        return None;
    };

    let options = options(attributes, operand.shape.len())?;

    if operand.values.is_empty() {
        return Some(ForwardTargets {
            targets: Vec::new(),
            narrow: false,
        });
    }

    let plan = plan_of(&operand.shape, &options.encode());
    let mut targets = vec![Target::Bits(0); operand.values.len()];

    for index in 0..plan.output_count {
        let lane = gather(&operand.values, &operand.shape, &plan, index);

        for (step, (value, error)) in row(&lane, family == "log_softmax_f64")
            .into_iter()
            .enumerate()
        {
            targets[place(&operand.shape, &plan, index, step)] = target(value, error);
        }
    }

    Some(ForwardTargets {
        targets,
        narrow: false,
    })
}

pub(crate) fn vjp(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    let [operand] = operands else {
        return None;
    };

    if seed.len() != operand.values.len() {
        return None;
    }

    let options = options(attributes, operand.shape.len())?;

    if operand.values.is_empty() {
        return Some(vec![SlotTargets {
            targets: Vec::new(),
            narrow: false,
        }]);
    }

    let plan = plan_of(&operand.shape, &options.encode());
    let logarithmic = family == "log_softmax_f64";
    let mut targets = vec![Target::Bits(0); operand.values.len()];

    for index in 0..plan.output_count {
        let lane = gather(&operand.values, &operand.shape, &plan, index);
        let seeds = gather(seed, &operand.shape, &plan, index);
        let saved = row(&lane, logarithmic);
        let mut total = DoubleDouble::zero();
        let mut absolute = 0.0;
        let mut saved_error = 0.0;

        for (&scale, &(value, error)) in seeds.iter().zip(&saved) {
            let term = if logarithmic {
                scale
            } else {
                scale * value.value()
            };

            if !term.is_finite() {
                total = DoubleDouble::from_f64(f64::NAN);
                break;
            }

            total = if logarithmic {
                total.add_f64(scale)
            } else {
                total.add(DoubleDouble::from_f64(scale).mul(DoubleDouble::from_f64(value.value())))
            };

            absolute += term.abs();
            if !logarithmic {
                saved_error += scale.abs() * (error + 64.0 * f64::from_bits(1));
            }
        }

        let gamma = gamma_f64(canonical_sum_depth_f64(lane.len()) + 64).unwrap();

        for (step, (&scale, &(value, error))) in seeds.iter().zip(&saved).enumerate() {
            let saved = value.value();
            let exact = if !saved.is_finite() || !total.value().is_finite() {
                DoubleDouble::from_f64(if logarithmic {
                    scale - saved.exp() * total.value()
                } else {
                    saved * (scale - total.value())
                })
            } else if logarithmic {
                let exponential = super::logsumexp::exponential(DoubleDouble::from_f64(saved));
                DoubleDouble::from_f64(scale).sub(exponential.mul(total))
            } else {
                DoubleDouble::from_f64(saved).mul(DoubleDouble::from_f64(scale).sub(total))
            };

            let magnitude = if logarithmic {
                saved.exp().abs()
            } else {
                saved.abs()
            };

            let local_error = if logarithmic {
                // The row sum uses only seeds. Saved-output error affects this
                // exponential through its upper endpoint (mean-value bound).
                let upper = (saved + error).next_up().exp().next_up();
                (upper * error + 64.0 * f64::from_bits(1)) * absolute
            } else {
                magnitude * saved_error
                    + (error + 64.0 * f64::from_bits(1)) * (scale.abs() + absolute)
            };

            let bound = gamma * (scale.abs() + magnitude * absolute) + local_error;
            targets[place(&operand.shape, &plan, index, step)] = target(exact, bound);
        }
    }

    Some(vec![SlotTargets {
        targets,
        narrow: false,
    }])
}
