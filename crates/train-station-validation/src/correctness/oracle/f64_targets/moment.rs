//! Independent double-double moments with propagated absolute rounding bounds.

use train_station::{VarOptions, canonical_sum_depth_f64};

use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_targets::{
    ForwardTargets, NonFinite, Target, WideOperand, non_finite,
};
use crate::correctness::oracle::f64_vjp::SlotTargets;

const UNIT: f64 = f64::EPSILON / 2.0;
const TINY: f64 = f64::from_bits(1);

/// Reference value and an absolute bound for the candidate's rounded stages.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Estimate {
    exact: DoubleDouble,
    error: f64,
}

impl Estimate {
    fn new(value: f64) -> Self {
        Self {
            exact: DoubleDouble::from_f64(value),
            error: 0.0,
        }
    }

    fn subtract(self, other: Self) -> Self {
        let exact = self.exact.sub(other.exact);
        let propagated = self.error + other.error;

        Self {
            exact,
            error: rounded_error(exact.value(), propagated)
                + reference_error(self.exact.value().abs() + other.exact.value().abs()),
        }
    }

    fn multiply(self, other: Self) -> Self {
        let exact = self.exact.mul(other.exact);
        let propagated = self.exact.value().abs() * other.error
            + other.exact.value().abs() * self.error
            + self.error * other.error;

        Self {
            exact,
            error: rounded_error(exact.value(), propagated)
                + reference_error(self.exact.value().abs() * other.exact.value().abs()),
        }
    }

    fn divide(self, other: Self) -> Self {
        let denominator = other.exact.value();
        let first = self.exact.div_f64(denominator);
        // Account for the low word of a double-double denominator independently of its F64
        // rounding. The correction uses its residual relative to the rounded denominator.
        let residual = other.exact.sub(DoubleDouble::from_f64(denominator));
        let exact = first.sub(first.mul(residual).div_f64(denominator));
        let lower = (denominator.abs() - other.error).next_down();

        if lower <= 0.0 || !lower.is_finite() {
            return Self {
                exact,
                error: f64::INFINITY,
            };
        }

        let propagated = (self.error + exact.value().abs() * other.error) / lower;

        Self {
            exact,
            error: rounded_error(exact.value(), propagated) + reference_error(exact.value().abs()),
        }
    }

    fn sqrt(self) -> Self {
        let first = self.exact.value().sqrt();

        if first == 0.0 {
            return Self {
                exact: DoubleDouble::zero(),
                error: self.error.sqrt() + TINY,
            };
        }

        let residual = self.exact.sub(DoubleDouble::two_prod(first, first));
        let exact = DoubleDouble::from_f64(first).add(residual.div_f64(2.0 * first));
        let lower_root = (self.exact.value() - self.error).max(0.0).sqrt();
        let propagated = self.error / (lower_root + first);

        Self {
            exact,
            error: rounded_error(exact.value(), propagated) + reference_error(first),
        }
    }

    fn target(self) -> Option<Target> {
        if !self.exact.value().is_finite() || !self.error.is_finite() {
            return None;
        }

        // Bounded's denominator is gamma(depth) * abs_sum. Encode the independently
        // propagated absolute bound without changing the common scorer or its threshold.
        let gamma = gamma_f64(1).expect("one F64 rounding");
        let abs_sum = (self.error / gamma).next_up();

        if !abs_sum.is_finite() {
            return None;
        }

        Some(Target::Bounded {
            exact: self.exact,
            abs_sum,
            depth: 1,
            f32_depth: 0,
        })
    }
}

fn rounded_error(value: f64, propagated: f64) -> f64 {
    // Upward slack also covers arithmetic used to assemble the bound; TINY covers gradual
    // underflow in a rounded stage, including underflow of its error term.
    ((propagated + UNIT * (value.abs() + propagated)) * (1.0 + 32.0 * UNIT)).next_up() + TINY
}

fn reference_error(magnitude: f64) -> f64 {
    // The DD transforms have at most a few dozen rounded low-word operations. Using
    // 64*u^2 per transform and a subnormal floor includes their uncertainty explicitly.
    (64.0 * UNIT * UNIT * magnitude).next_up() + 16.0 * TINY
}

fn sum(terms: &[Estimate]) -> Estimate {
    let mut exact = DoubleDouble::zero();
    let mut magnitude = 0.0;
    let mut propagated = 0.0;

    for term in terms {
        exact = exact.add(term.exact);
        magnitude = (magnitude + (term.exact.value().abs() + term.error).next_up()).next_up();
        propagated = (propagated + term.error).next_up();
    }

    let depth = canonical_sum_depth_f64(terms.len());
    let gamma = gamma_f64(depth).expect("fixture reduction depth");
    let count = terms.len() as f64;

    Estimate {
        exact,
        error: ((propagated + gamma * magnitude + count * reference_error(magnitude))
            * (1.0 + 32.0 * UNIT))
            .next_up()
            + count * TINY,
    }
}

fn moments(lane: &[f64], correction: usize) -> (Estimate, Estimate) {
    let terms: Vec<_> = lane.iter().copied().map(Estimate::new).collect();
    let mean = sum(&terms).divide(Estimate::new(lane.len() as f64));
    let squares: Vec<_> = terms
        .into_iter()
        .map(|value| {
            let delta = value.subtract(mean);
            delta.multiply(delta)
        })
        .collect();
    let variance =
        sum(&squares).divide(Estimate::new(lane.len().saturating_sub(correction) as f64));

    (mean, variance)
}

/// Certify the class of the rounded squared-deviation sum before division by zero.
fn zero_divisor_class(lane: &[f64]) -> Option<NonFinite> {
    let terms: Vec<_> = lane.iter().copied().map(Estimate::new).collect();
    let total = sum(&terms);

    if !total.exact.value().is_finite() || total.exact.value().abs() + total.error >= f64::MAX {
        return None;
    }

    let mean = total.divide(Estimate::new(lane.len() as f64));
    let mut all_zero = true;
    let mut positive = false;

    for value in terms {
        let delta = value.subtract(mean);
        if !delta.exact.value().is_finite() || !delta.error.is_finite() {
            return None;
        }

        let upper = (delta.exact.value().abs() + delta.error).next_up();
        let lower = (delta.exact.value().abs() - delta.error).next_down();

        // Below 2^-538 the squared term rounds to zero; at or above 2^-537
        // it is at least the smallest subnormal. The intervening interval is unclassified.
        all_zero &= upper < 2.0f64.powi(-538);
        positive |= lower >= 2.0f64.powi(-537);
    }

    if all_zero {
        Some(NonFinite::Nan)
    } else if positive {
        Some(NonFinite::PosInf)
    } else {
        None
    }
}

fn exact_constant(lane: &[f64]) -> bool {
    let value = lane[0];

    if !lane.iter().all(|other| *other == value) || !value.is_finite() {
        return false;
    }

    let bits = value.to_bits() & !(1 << 63);
    let fraction = bits & ((1 << 52) - 1);
    let power_of_two = if bits >> 52 == 0 {
        fraction.is_power_of_two()
    } else {
        fraction == 0
    };

    // Every partial is an integer multiple of the same power of two. These bounds
    // make every partial sum exact and finite, and its final division recovers value.
    value == 0.0
        || (power_of_two
            && lane.len() as u128 <= (1u128 << 53)
            && (value * lane.len() as f64).is_finite())
}

fn forward_row(lane: &[f64], correction: usize, deviation: bool) -> Option<Target> {
    if lane.is_empty() || lane.iter().any(|value| !value.is_finite()) {
        return Some(Target::Class(NonFinite::Nan));
    }
    if lane.len() <= correction {
        return Some(Target::Class(if exact_constant(lane) {
            NonFinite::Nan
        } else {
            zero_divisor_class(lane)?
        }));
    }

    let (_, variance) = moments(lane, correction);
    if deviation { variance.sqrt() } else { variance }.target()
}

pub(crate) fn forward(
    family: &str,
    operands: &[WideOperand],
    attributes: &[u8],
) -> Option<ForwardTargets> {
    let [operand] = operands else {
        return None;
    };

    let options = VarOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, &attributes[8..]);

    Some(ForwardTargets {
        targets: (0..plan.output_count)
            .map(|row| {
                let lane = gather(&operand.values, &operand.shape, &plan, row);
                forward_row(&lane, options.correction(), family == "std_f64")
            })
            .collect::<Option<Vec<_>>>()?,
        narrow: false,
    })
}

fn scalar_target(value: f64) -> Target {
    non_finite(value).map_or(Target::Bits(value.to_bits()), Target::Class)
}

fn exceptional_gradient(
    lane: &[f64],
    seed: f64,
    (correction, whole, deviation): (usize, bool, bool),
) -> Option<Vec<Target>> {
    let dof = lane.len() as f64 - correction as f64;
    let constant = lane.iter().all(|value| *value == lane[0]);

    let mean = if lane.iter().all(|value| value.is_finite()) {
        let total = lane
            .iter()
            .fold(DoubleDouble::zero(), |sum, value| sum.add_f64(*value));
        total.div_f64(lane.len() as f64).value()
    } else {
        lane.iter().sum::<f64>() / lane.len() as f64
    };

    let scale = if deviation {
        let variance = if lane.iter().any(|value| !value.is_finite()) {
            f64::NAN
        } else if constant {
            0.0 / lane.len().saturating_sub(correction) as f64
        } else if dof <= 0.0 {
            match forward_row(lane, correction, false)? {
                Target::Class(NonFinite::PosInf) => f64::INFINITY,
                Target::Class(NonFinite::Nan) => f64::NAN,
                _ => return None,
            }
        } else {
            moments(lane, correction).1.exact.value()
        };

        let std = variance.sqrt();
        if std == 0.0 { 0.0 } else { seed / (2.0 * std) }
    } else {
        seed
    };

    Some(
        lane.iter()
            .map(|&value| {
                let gradient = if whole && dof <= 0.0 {
                    scale
                        * if value == mean {
                            f64::NAN
                        } else {
                            f64::INFINITY
                        }
                } else {
                    (2.0 / dof) * scale * (value - mean)
                };

                scalar_target(gradient)
            })
            .collect(),
    )
}

fn gradient_row(
    lane: &[f64],
    seed: f64,
    (correction, whole, deviation): (usize, bool, bool),
) -> Option<Vec<Target>> {
    if lane.is_empty() {
        return Some(Vec::new());
    }

    let finite = lane.iter().all(|value| value.is_finite());
    let constant = lane.iter().all(|value| *value == lane[0]);

    if finite && constant && !exact_constant(lane) {
        return None;
    }

    if lane.len() <= correction || constant || !seed.is_finite() || !finite {
        return exceptional_gradient(lane, seed, (correction, whole, deviation));
    }

    let (mean, variance) = moments(lane, correction);
    let seed = if deviation {
        // Std saves its published F64 output. The forward bound includes that publication
        // and its root rounding, and is propagated through the seeded division here.
        Estimate::new(seed).divide(variance.sqrt().multiply(Estimate::new(2.0)))
    } else {
        Estimate::new(seed)
    };
    let factor = Estimate::new(2.0).divide(Estimate::new(lane.len() as f64 - correction as f64));

    lane.iter()
        .map(|&value| {
            factor
                .multiply(seed)
                .multiply(Estimate::new(value).subtract(mean))
                .target()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vjp(
    family: &str,
    operands: &[WideOperand],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<SlotTargets>> {
    let [operand] = operands else {
        return None;
    };

    let options = VarOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, &attributes[8..]);

    if seed.len() != plan.output_count {
        return None;
    }

    let whole = options.dims().is_empty() || operand.shape.is_empty();
    let mut targets = vec![Target::Bits(0); operand.values.len()];

    for (row, &seed) in seed.iter().enumerate() {
        let lane = gather(&operand.values, &operand.shape, &plan, row);
        let local = gradient_row(
            &lane,
            seed,
            (options.correction(), whole, family == "std_f64"),
        )?;

        for (step, target) in local.into_iter().enumerate() {
            targets[place(&operand.shape, &plan, row, step)] = target;
        }
    }

    Some(vec![SlotTargets {
        targets,
        narrow: false,
    }])
}

#[cfg(test)]
mod tests;
