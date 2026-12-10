//! Independent norm targets: DD sums and propagated rounding/power enclosures.

use train_station::{NormOptions, canonical_sum_depth_f64};

use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::f64_score::gamma_f64;
use crate::correctness::oracle::f64_targets::{ForwardTargets, Target, WideOperand, non_finite};
use crate::correctness::oracle::f64_vjp::SlotTargets;
use crate::correctness::oracle::pow_base_model::real_pow_enclosure;

const UNIT: f64 = f64::EPSILON / 2.0;
const TINY: f64 = f64::from_bits(1);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Estimate {
    exact: DoubleDouble,
    error: f64,
}

impl Estimate {
    fn point(value: f64) -> Self {
        Self {
            exact: if value.to_bits() == (-0.0f64).to_bits() {
                DoubleDouble::zero().neg()
            } else {
                DoubleDouble::from_f64(value)
            },
            error: 0.0,
        }
    }

    fn multiply(self, right: Self) -> Self {
        let (left_value, right_value) = (self.exact.value(), right.exact.value());
        if !left_value.is_finite() || !right_value.is_finite() {
            return Self::point(left_value * right_value);
        }
        if self.error == 0.0 && right.error == 0.0 && (left_value == 0.0 || right_value == 0.0) {
            return Self::point(left_value * right_value);
        }
        if (left_value * right_value).is_infinite() {
            return Self::point(left_value * right_value);
        }

        let exact = self.exact.mul(right.exact);
        let propagated = left_value.abs() * right.error
            + right_value.abs() * self.error
            + self.error * right.error;

        Self {
            exact,
            error: rounded_error(exact.value(), propagated),
        }
    }

    fn divide(self, right: Self) -> Option<Self> {
        let (numerator, denominator) = (self.exact.value(), right.exact.value());
        if !numerator.is_finite() || !denominator.is_finite() || denominator == 0.0 {
            return Some(Self::point(numerator / denominator));
        }

        let lower = (denominator.abs() - right.error).next_down();
        if lower <= 0.0 {
            return None;
        }
        if numerator == 0.0 && self.error == 0.0 {
            return Some(Self::point(numerator / denominator));
        }

        let first = self.exact.div_f64(denominator);
        let residual = right.exact.sub(DoubleDouble::from_f64(denominator));
        let exact = first.sub(first.mul(residual).div_f64(denominator));

        Some(Self {
            exact,
            error: rounded_error(
                exact.value(),
                (self.error + exact.value().abs() * right.error) / lower,
            ),
        })
    }

    fn power(self, exponent: f64) -> Option<Self> {
        let value = self.exact.value();
        if self.error == 0.0 && (value == 0.0 || !value.is_finite() || exponent == 0.0) {
            return Some(Self::point(real_pow_enclosure(value, exponent)[0]));
        }

        let low = (value - self.error).next_down().max(0.0);
        let high = (value + self.error).next_up();
        let first = real_pow_enclosure(low, exponent);
        let last = real_pow_enclosure(high, exponent);
        let endpoints = [first[0], first[1], last[0], last[1]];

        if endpoints.iter().all(|point| *point == f64::INFINITY) {
            return Some(Self::point(f64::INFINITY));
        }
        if endpoints.iter().all(|point| *point == 0.0) {
            return Some(Self::point(0.0));
        }
        if endpoints.iter().any(|point| !point.is_finite()) {
            return None;
        }

        let lower = endpoints.iter().copied().fold(f64::INFINITY, f64::min);
        let upper = endpoints.iter().copied().fold(0.0, f64::max);
        let exact = DoubleDouble::two_sum(lower, (upper - lower) * 0.5);

        // Both independent endpoints are retained. Eight roundings include endpoint
        // publication and the scalar libm power allowance used by the existing pow oracle.
        Some(Self {
            exact,
            error: ((upper - lower) * 0.5 + gamma_f64(8)? * upper).next_up() + TINY,
        })
    }

    fn target(self) -> Option<Target> {
        if let Some(class) = non_finite(self.exact.value()) {
            return Some(Target::Class(class));
        }
        if self.error == 0.0 {
            return Some(Target::Bits(self.exact.value().to_bits()));
        }

        let abs_sum = (self.error / gamma_f64(1)?).next_up();
        abs_sum.is_finite().then_some(Target::Bounded {
            exact: self.exact,
            abs_sum,
            depth: 1,
            f32_depth: 0,
        })
    }
}

fn rounded_error(value: f64, propagated: f64) -> f64 {
    // The DD transforms contribute O(u^2); upward slack also covers bound assembly.
    ((propagated + UNIT * (value.abs() + propagated) + 64.0 * UNIT * UNIT * value.abs())
        * (1.0 + 32.0 * UNIT))
        .next_up()
        + TINY
}

fn sum(terms: &[Estimate]) -> Option<Estimate> {
    if terms.iter().any(|term| term.exact.value().is_nan()) {
        return Some(Estimate::point(f64::NAN));
    }
    if terms.iter().any(|term| term.exact.value().is_infinite()) {
        return Some(Estimate::point(f64::INFINITY));
    }

    let mut exact = DoubleDouble::zero();
    let mut magnitude = 0.0;
    let mut propagated = 0.0;

    for term in terms {
        exact = exact.add(term.exact);
        magnitude = (magnitude + term.exact.value().abs() + term.error).next_up();
        propagated = (propagated + term.error).next_up();
    }

    if !exact.value().is_finite() || !magnitude.is_finite() {
        return None;
    }

    let count = terms.len() as f64;
    let error = propagated + gamma_f64(canonical_sum_depth_f64(terms.len()))? * magnitude;

    Some(Estimate {
        exact,
        error: ((error + count * 64.0 * UNIT * UNIT * magnitude) * (1.0 + 32.0 * UNIT)).next_up()
            + count * TINY,
    })
}

fn norm(lane: &[f64], order: f64) -> Option<Estimate> {
    if order == 0.0 {
        return Some(Estimate::point(
            lane.iter().filter(|value| **value != 0.0).count() as f64,
        ));
    }
    if lane.len() == 1 {
        return Some(Estimate::point(lane[0].abs()));
    }
    if lane.is_empty() {
        return Some(Estimate::point(0.0));
    }
    if lane.iter().any(|value| value.is_nan()) {
        return Some(Estimate::point(f64::NAN));
    }
    if order.is_infinite() {
        let initial = if order > 0.0 { 0.0 } else { f64::INFINITY };
        let value = lane
            .iter()
            .map(|value| value.abs())
            .fold(initial, |left, right| {
                if order > 0.0 {
                    left.max(right)
                } else {
                    left.min(right)
                }
            });

        return Some(Estimate::point(value));
    }
    if lane.iter().all(|value| *value == 0.0) {
        return Some(Estimate::point(0.0));
    }

    let terms = lane
        .iter()
        .map(|value| {
            let absolute = Estimate::point(value.abs());
            if order == 2.0 {
                if (value * value).is_infinite() {
                    Some(Estimate::point(f64::INFINITY))
                } else {
                    Some(absolute.multiply(absolute))
                }
            } else if order == 1.0 {
                Some(absolute)
            } else {
                absolute.power(order)
            }
        })
        .collect::<Option<Vec<_>>>()?;

    let total = sum(&terms)?;
    total.power(1.0 / order)
}

fn sign(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn gradient(lane: &[f64], seed: f64, order: f64) -> Option<Vec<Target>> {
    if order == 0.0 {
        return Some(vec![Target::Bits(0); lane.len()]);
    }
    if order == 1.0 {
        return lane
            .iter()
            .map(|value| Estimate::point(sign(*value) * seed).target())
            .collect();
    }

    let norm = norm(lane, order)?;
    let scale = Estimate::point(seed);

    if order.is_infinite() {
        let tied = |value: f64| value.abs() == norm.exact.value() || value.is_nan();
        let count = lane.iter().filter(|value| tied(**value)).count() as f64;

        return lane
            .iter()
            .map(|value| {
                Estimate::point(sign(*value) * ((seed / count) * f64::from(u8::from(tied(*value)))))
                    .target()
            })
            .collect();
    }

    lane.iter()
        .map(|&value| {
            let input = Estimate::point(value);
            let absolute = Estimate::point(value.abs());
            let signed = Estimate::point(sign(value));

            let result = if order == 2.0 {
                scale.multiply(if norm.exact.value() == 0.0 {
                    Estimate::point(0.0)
                } else {
                    input.divide(norm)?
                })
            } else if order < 1.0 {
                let magnitude = if value == 0.0 {
                    Estimate::point(0.0)
                } else {
                    absolute.power(order - 1.0)?
                };
                signed
                    .multiply(magnitude)
                    .multiply(scale)
                    .multiply(norm.power(1.0 - order)?)
            } else {
                let factor = if norm.exact.value() == 0.0 {
                    Estimate::point(0.0)
                } else {
                    scale.divide(norm.power(order - 1.0)?)?
                };
                if order < 2.0 {
                    signed
                        .multiply(absolute.power(order - 1.0)?)
                        .multiply(factor)
                } else {
                    input
                        .multiply(absolute.power(order - 2.0)?)
                        .multiply(factor)
                }
            };

            result.target()
        })
        .collect()
}

pub(crate) fn forward(operands: &[WideOperand], attributes: &[u8]) -> Option<ForwardTargets> {
    let [operand] = operands else {
        return None;
    };

    let options = NormOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, &attributes[4..]);

    Some(ForwardTargets {
        targets: (0..plan.output_count)
            .map(|row| {
                let lane = gather(&operand.values, &operand.shape, &plan, row);
                norm(&lane, f64::from(options.p()))?.target()
            })
            .collect::<Option<Vec<_>>>()?,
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

    let options = NormOptions::decode(attributes).ok()?;
    let plan = plan_of(&operand.shape, &attributes[4..]);

    if seed.len() != plan.output_count {
        return None;
    }

    let mut targets = vec![Target::Bits(0); operand.values.len()];
    for (row, &seed) in seed.iter().enumerate() {
        let lane = gather(&operand.values, &operand.shape, &plan, row);

        for (step, target) in gradient(&lane, seed, f64::from(options.p()))?
            .into_iter()
            .enumerate()
        {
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
