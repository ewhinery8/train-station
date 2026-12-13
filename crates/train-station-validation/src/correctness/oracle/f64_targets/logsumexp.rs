//! Independent DD exponential series, DD sum and logarithm targets for logsumexp.

use train_station::canonical_sum_depth_f64;

use super::{ForwardTargets, Target, WideOperand, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::pow_base_model::real_log;

const TINY: f64 = f64::from_bits(1);

pub(in crate::correctness::oracle) fn exponential(mut argument: DoubleDouble) -> DoubleDouble {
    if argument.value() < -745.0 {
        return DoubleDouble::zero();
    }

    let mut squarings = 0;
    while argument.value().abs() > 0.03125 {
        argument = argument.scale(0.5);
        squarings += 1;
    }

    let mut result = DoubleDouble::from_f64(1.0);
    for denominator in (1..=24).rev() {
        result =
            DoubleDouble::from_f64(1.0).add(argument.mul(result).div_f64(f64::from(denominator)));
    }

    for _ in 0..squarings {
        result = result.mul(result);
    }

    result
}

/// Value and absolute candidate rounding envelope. The DD reference uncertainty is
/// included in 64 extra roundings plus the gradual-underflow floor.
fn row(lane: &[f64]) -> (DoubleDouble, f64) {
    let maximum = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if lane.iter().any(|value| value.is_nan()) {
        return (DoubleDouble::from_f64(f64::NAN), 0.0);
    }
    if maximum.is_infinite() {
        return (DoubleDouble::from_f64(maximum), 0.0);
    }

    let total = lane.iter().fold(DoubleDouble::zero(), |sum, &value| {
        // Error-free finite transforms are undefined on infinity, including an
        // overflowing finite subtraction. Both cases contribute zero mass here.
        if value - maximum < -745.0 {
            sum
        } else {
            sum.add(exponential(DoubleDouble::two_sum(value, -maximum)))
        }
    });
    let rounded = total.value();
    let logarithm =
        real_log(rounded).add(total.sub(DoubleDouble::from_f64(rounded)).div_f64(rounded));
    let exact = DoubleDouble::from_f64(maximum).add(logarithm);
    let magnitude = maximum.abs() + logarithm.value().abs() + 1.0;
    let error = gamma_f64(canonical_sum_depth_f64(lane.len()) + 64).unwrap() * magnitude;

    (exact, error + 64.0 * TINY)
}

fn target(value: DoubleDouble, error: f64) -> Target {
    non_finite(value.value()).map_or_else(
        || Target::Bounded {
            exact: value,
            abs_sum: (error / gamma_f64(1).unwrap()).next_up(),
            depth: 1,
            f32_depth: 0,
        },
        Target::Class,
    )
}

pub(crate) fn forward(operands: &[WideOperand], attributes: &[u8]) -> Option<ForwardTargets> {
    let [operand] = operands else {
        return None;
    };

    train_station::ReduceOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, attributes);

    Some(ForwardTargets {
        targets: (0..plan.output_count)
            .map(|index| {
                let lane = gather(&operand.values, &operand.shape, &plan, index);
                let (value, error) = row(&lane);
                target(value, error)
            })
            .collect(),
        narrow: false,
    })
}

pub(crate) fn vjp(
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    let [operand] = operands else {
        return None;
    };

    train_station::ReduceOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, attributes);

    if plan.output_count != seed.len() {
        return None;
    }

    let mut targets = vec![Target::Bits(0); operand.values.len()];
    for (index, &scale) in seed.iter().enumerate() {
        let lane = gather(&operand.values, &operand.shape, &plan, index);
        let (normalizer, normalizer_error) = row(&lane);
        let saved = normalizer.value();

        for (step, &value) in lane.iter().enumerate() {
            let derivative = scale * (value - saved).exp();
            let local = if !derivative.is_finite() || !saved.is_finite() {
                target(DoubleDouble::from_f64(derivative), 0.0)
            } else if value - saved < -745.0 {
                Target::Bits(derivative.to_bits())
            } else if value == saved && saved.abs() > 1.0e100 {
                // ln(count) is far below half an ULP, so saved equals the maximum exactly.
                Target::Bits(scale.to_bits())
            } else {
                let delta = DoubleDouble::two_sum(value, -saved);
                let exact = exponential(delta).mul(DoubleDouble::from_f64(scale));
                let error =
                    exact.value().abs() * (normalizer_error + 64.0 * f64::EPSILON) + 64.0 * TINY;
                target(exact, error)
            };

            targets[place(&operand.shape, &plan, index, step)] = local;
        }
    }

    Some(vec![SlotTargets {
        targets,
        narrow: false,
    }])
}
