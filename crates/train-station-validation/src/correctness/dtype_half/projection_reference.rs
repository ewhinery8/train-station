//! Independent canonical F32 projection targets and a-priori contraction bounds.

use super::projection::{Shape, rows};
use super::{Scenario, compare_power, decode, encode, sum};
use crate::correctness::oracle::gamma_d;
use crate::correctness::{CheckStatus, ComparisonMetrics, ComparisonOutcome, compare_structure};
use crate::worker::EncodedTensor;

#[derive(Clone, Copy, Debug)]
pub(super) struct Target {
    pub(super) value: f32,
    pub(super) exact: f64,
    pub(super) absolute: f64,
    pub(super) depth: u64,
}

fn dot(terms: impl Iterator<Item = (f32, f32)>) -> Target {
    let mut result = Target {
        value: 0.0,
        exact: 0.0,
        absolute: 0.0,
        depth: 0,
    };

    for (left, right) in terms {
        let product = f64::from(left) * f64::from(right);
        result.value = (product + f64::from(result.value)) as f32;
        result.exact += product;
        result.absolute += product.abs();
        result.depth += 1;
    }

    result
}

pub(super) fn reduced(terms: impl Iterator<Item = (f32, f32)>) -> Target {
    let pairs: Vec<_> = terms.collect();
    let mut result = dot(pairs.iter().copied());
    result.value = sum(&pairs
        .iter()
        .map(|&(left, right)| (f64::from(left) * f64::from(right)) as f32)
        .collect::<Vec<_>>());
    result.depth = 1 + train_station::canonical_sum_depth(pairs.len());

    result
}

pub(super) fn targets(
    shape: Shape,
    (linear, vector, bias, brain): (bool, bool, bool, bool),
    (input, weight, biases, seed): (&[f32], &[f32], &[f32], &[f32]),
) -> (Vec<Target>, Vec<Target>, Vec<Target>) {
    let Shape {
        batches,
        rows,
        columns,
        inner,
    } = shape;

    let round = |value| decode(encode(f64::from(value), brain), brain) as f32;
    let weight_at = |batch: usize, k: usize, column: usize| {
        if linear {
            weight[column * inner + k]
        } else {
            weight[(batch * inner + k) * columns + column]
        }
    };

    let mut output = Vec::new();
    let mut input_gradient = Vec::new();
    let mut weight_gradient = Vec::new();

    for batch in 0..batches {
        for row in 0..rows {
            for (column, &bias_value) in biases.iter().enumerate() {
                let mut target = dot((0..inner).map(|k| {
                    (
                        input[(batch * rows + row) * inner + k],
                        weight_at(batch, k, column),
                    )
                }));

                if bias {
                    if vector {
                        target.value = round(target.value);
                    }
                    target.value = if !vector && inner == 0 {
                        bias_value
                    } else {
                        target.value + bias_value
                    };
                    target.exact += f64::from(bias_value);
                    target.absolute += f64::from(bias_value).abs();
                    target.depth += 1;
                }

                output.push(target);
            }

            for k in 0..inner {
                input_gradient.push(dot((0..columns).map(|column| {
                    (
                        seed[(batch * rows + row) * columns + column],
                        weight_at(batch, k, column),
                    )
                })));
            }
        }
    }

    if linear {
        for column in 0..columns {
            for k in 0..inner {
                let terms = (0..batches * rows)
                    .map(|row| (seed[row * columns + column], input[row * inner + k]));
                // More than one row is one contraction over the rows; one row keeps the
                // rounded product.
                weight_gradient.push(if batches * rows > 1 {
                    dot(terms)
                } else {
                    reduced(terms)
                });
            }
        }
    } else {
        for batch in 0..batches {
            for k in 0..inner {
                for column in 0..columns {
                    weight_gradient.push(dot((0..rows).map(|row| {
                        (
                            input[(batch * rows + row) * inner + k],
                            seed[(batch * rows + row) * columns + column],
                        )
                    })));
                }
            }
        }
    }

    (output, input_gradient, weight_gradient)
}

/// Candidate checks retain the exact canonical chain as well as the mathematical bound.
/// Native results use the same a-priori bound, allowing a different legal reduction order.
pub(in crate::correctness) fn compare(
    family: &str,
    scenario: &Scenario,
    actual: &[EncodedTensor],
    gradient: Option<usize>,
    canonical: bool,
) -> ComparisonOutcome {
    let expected = gradient.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
    let structural = compare_structure(actual, std::slice::from_ref(expected));

    if structural.status() != CheckStatus::Pass {
        return structural;
    }

    if !actual[0].bytes().len().is_multiple_of(2) {
        return outcome(CheckStatus::Fail, "half byte width", 0.0);
    }

    if canonical {
        let exact = compare_power(actual, std::slice::from_ref(expected), scenario.brain);
        if exact.status() != CheckStatus::Pass {
            return exact;
        }
    }

    let row = rows(family, scenario.brain)
        .into_iter()
        .find(|row| row.scenario.name == scenario.name)
        .expect("registered projection row");
    let targets = &row.targets[gradient.map_or(0, |slot| slot + 1)];

    let mut ratio = 0.0f64;
    for (bytes, target) in actual[0].bytes().as_chunks::<2>().0.iter().zip(targets) {
        let got = decode(u16::from_le_bytes(*bytes), scenario.brain);
        let expected = decode(
            encode(f64::from(target.value), scenario.brain),
            scenario.brain,
        );

        if !expected.is_finite() || !got.is_finite() || expected == 0.0 {
            if !(expected.is_nan() && got.is_nan() || expected.to_bits() == got.to_bits()) {
                return outcome(CheckStatus::Fail, "contraction class or zero sign", ratio);
            }
            continue;
        }

        let half_unit = 2f64.powi(if scenario.brain { -8 } else { -11 });
        let minimum = decode(1, scenario.brain);

        // The fixture sums/products have <= 22 significant bits per product; F64
        // accumulates them exactly. Include F32 underflow and final half rounding.
        let arithmetic_error = gamma_d(target.depth).expect("bounded fixture depth")
            * target.absolute
            + target.depth as f64 * 2f64.powi(-150);

        let staged = if gradient.is_none() && scenario.name.ends_with("unfused_bias") {
            half_unit * (target.absolute + arithmetic_error) + minimum * 0.5
        } else {
            0.0
        };

        let prior_error = arithmetic_error + staged;
        let allowed = prior_error + half_unit * (target.exact.abs() + prior_error) + minimum * 0.5;
        let error = (got - target.exact).abs();

        let current = if allowed == 0.0 {
            if error == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            error / allowed
        };
        ratio = ratio.max(current);

        if current > 1.0 {
            return outcome(
                CheckStatus::Fail,
                "contraction error-bound ratio exceeds one",
                ratio,
            );
        }
    }

    outcome(CheckStatus::Pass, "contraction error-bound ratio", ratio)
}

fn outcome(status: CheckStatus, reason: &str, ratio: f64) -> ComparisonOutcome {
    ComparisonOutcome {
        status,
        reason: Some(reason.into()),
        metrics: Some(ComparisonMetrics {
            max_abs: 0.0,
            max_rel: ratio,
            rms: 0.0,
            mismatches: u64::from(status == CheckStatus::Fail),
        }),
    }
}
