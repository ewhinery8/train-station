//! Conditioned normalization forward and derivative bounds for the declared dataflow.
use super::{AccuracyReport, AccuracyReportBuilder, CanonicalKind, OracleStatus, ScoreKind};
use crate::contract::NormalizationWords;
use crate::correctness::oracle::score::{ObservedGradients, ObservedOutput, ScoredCase};
use crate::correctness::oracle::training_interval::{Interval, statistics, sum};

pub(super) struct Bounds {
    pub(super) output: Vec<Interval>,
    pub(super) gradients: Vec<Vec<Interval>>,
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (family, inputs, shapes, attributes) = case;

    if family.ends_with("_primitives") {
        return super::training_primitive_bounds::evaluate(case, seed);
    }
    if family == "cross_entropy" {
        return super::training_entropy::evaluate(case, seed);
    }
    if family == "scaled_dot_product_attention" {
        return super::training_attention_bounds::evaluate(case, seed);
    }

    let words = NormalizationWords::decode(attributes).ok()?.0;
    let shape = shapes.first()?;
    let rank = usize::try_from(words[0]).ok()?;

    if rank == 0 || rank > shape.len() {
        return None;
    }

    let extent: usize = shape[shape.len() - rank..].iter().product();
    let rows: usize = shape[..shape.len() - rank].iter().product();

    if extent > (1usize << 53) || rows > (1usize << 53) {
        return None;
    }

    let layer = family == "layer_norm";
    let weight = words[1] & 1 != 0;
    let bias = words[1] & 2 != 0;

    let mut output = vec![Interval::point(0.0); inputs[0].len()];
    let mut gradients: Vec<_> = inputs
        .iter()
        .map(|input| vec![Interval::point(0.0); input.len()])
        .collect();

    let mut parameter_terms: Vec<Vec<Vec<Interval>>> = if seed.is_some() {
        (1..inputs.len())
            .map(|_| (0..extent).map(|_| Vec::with_capacity(rows)).collect())
            .collect()
    } else {
        Vec::new()
    };

    for row in 0..rows {
        let lane: Vec<_> = inputs[0][row * extent..(row + 1) * extent]
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        let (mean, rstd) = statistics(&lane, layer, f64::from_bits(words[2]));
        let unit: Vec<_> = lane
            .iter()
            .map(|&value| Interval::point(value).sub(mean).mul(rstd))
            .collect();

        let mut weighted = Vec::with_capacity(extent);
        for column in 0..extent {
            let index = row * extent + column;
            let mut value = unit[column].f32();
            if weight {
                value = value
                    .mul(Interval::point(f64::from(inputs[1][column])))
                    .f32();
            }
            if bias {
                value = value
                    .add(Interval::point(f64::from(
                        inputs[1 + usize::from(weight)][column],
                    )))
                    .f32();
            }

            output[index] = value;

            if let Some(seed) = seed {
                let cotangent = Interval::point(f64::from(seed[index]));
                weighted.push(if weight {
                    cotangent.mul(Interval::point(f64::from(inputs[1][column])))
                } else {
                    cotangent
                });
                if weight {
                    parameter_terms[0][column].push(cotangent.mul(unit[column].f32()));
                }
                if bias {
                    parameter_terms[usize::from(weight)][column].push(cotangent);
                }
            }
        }

        if seed.is_some() {
            let input_gradient = row_input_gradient(&weighted, &unit, (rstd, layer));
            gradients[0][row * extent..(row + 1) * extent].copy_from_slice(&input_gradient);
        }
    }

    if seed.is_some() {
        for (slot, terms) in parameter_terms.iter().enumerate() {
            for (column, values) in terms.iter().enumerate() {
                gradients[slot + 1][column] = sum(values).f32();
            }
        }
    }

    Some(Bounds { output, gradients })
}

/// Reverse stage of one row: input gradient from the weighted output cotangents.
fn row_input_gradient(
    weighted: &[Interval],
    unit: &[Interval],
    (rstd, layer): (Interval, bool),
) -> Vec<Interval> {
    let extent = weighted.len();
    let denominator = Interval::point(extent as f64);
    let average = if layer {
        sum(weighted).div(denominator)
    } else {
        Interval::point(0.0)
    };

    let products: Vec<_> = weighted
        .iter()
        .zip(unit)
        .map(|(&weight, &unit)| weight.mul(unit))
        .collect();
    let average_product = sum(&products).div(denominator);

    (0..extent)
        .map(|column| {
            weighted[column]
                .sub(average)
                .sub(unit[column].mul(average_product))
                .mul(rstd)
                .f32()
        })
        .collect()
}

fn score_slots(observed: &[f32], ideal: &[f64], bounds: &[Interval]) -> (OracleStatus, f64) {
    if observed.len() != ideal.len() || observed.len() != bounds.len() {
        return (OracleStatus::Fail, f64::INFINITY);
    }
    let mut status = OracleStatus::Pass;
    let mut ratio = 0.0f64;

    for ((&actual, &truth), bound) in observed.iter().zip(ideal).zip(bounds) {
        let point_nan = bound.lo.is_nan() && bound.hi.is_nan();
        let point_infinite = bound.lo.is_infinite() && bound.lo == bound.hi;
        let finite_interval = bound.lo.is_finite() && bound.hi.is_finite();
        let overflow_midpoint = f64::from(f32::MAX) + f64::from_bits(1126u64 << 52);
        let proven_positive_overflow = bound.lo >= overflow_midpoint;
        let proven_negative_overflow = bound.hi <= -overflow_midpoint;

        if actual.is_infinite() {
            let proven = if actual.is_sign_positive() {
                proven_positive_overflow
            } else {
                proven_negative_overflow
            };

            if proven && !truth.is_nan() {
                continue;
            }

            status = status.combine(if finite_interval || point_nan {
                OracleStatus::Fail
            } else {
                OracleStatus::Inconclusive
            });
            continue;
        }

        if truth.is_nan() || truth.is_infinite() {
            if !point_nan && !point_infinite {
                status = status.combine(OracleStatus::Inconclusive);
                continue;
            }

            let equal = truth.is_nan() && actual.is_nan() && point_nan;
            if !equal {
                status = OracleStatus::Fail;
            }
            continue;
        }

        if !finite_interval {
            status = status.combine(OracleStatus::Inconclusive);
            continue;
        }

        if !actual.is_finite() {
            status = OracleStatus::Fail;
            continue;
        }

        // Exact-real Welford/Chan equals centered variance. The same interval
        // encloses both that real program and every declared floating rounding.
        // Its diameter therefore bounds mathematical error independently of the
        // centered DD point estimate, which is retained only as a diagnostic.
        let diameter = bound.hi - bound.lo;
        let enclosed = f64::from(actual) >= bound.lo && f64::from(actual) <= bound.hi;
        let distance = (f64::from(actual) - bound.lo)
            .abs()
            .max((bound.hi - f64::from(actual)).abs());
        let lane_ratio = if diameter == 0.0 {
            if enclosed { 0.0 } else { f64::INFINITY }
        } else {
            distance / diameter
        };

        ratio = ratio.max(lane_ratio);

        if !enclosed {
            status = OracleStatus::Fail;
        }
        if lane_ratio > 1.0 {
            status = OracleStatus::Fail;
        }
    }

    (status, ratio)
}

fn report(status: OracleStatus, ratio: f64) -> AccuracyReport {
    AccuracyReportBuilder {
        status,
        score_kind: ScoreKind::BoundRatio,
        canonical_kind: CanonicalKind::Canonical,
        max_ulp: None,
        ulp_histogram: None,
        bound_ratio_max: Some(ratio),
        reason: (status != OracleStatus::Pass)
            .then(|| "training outward dataflow interval mismatch or uncertainty".into()),
        exactness: "independent_real_and_rounded_outward_training_dataflow",
    }
    .finish()
}

pub(super) fn forward(case: ScoredCase<'_>, observed: ObservedOutput<'_>) -> AccuracyReport {
    let inputs: Vec<_> = case
        .1
        .iter()
        .map(|input| input.iter().map(|&value| f64::from(value)).collect())
        .collect();

    let ideal = super::eval_training::forward(case.0, (&inputs, case.2), case.3);
    let bounds = evaluate(case, None);

    match (ideal, bounds) {
        (Some(ideal), Some(bounds)) => {
            let (status, ratio) = score_slots(observed.0, &ideal.values, &bounds.output);
            report(status, ratio)
        }
        _ => report(OracleStatus::Inconclusive, 0.0),
    }
}

pub(super) fn gradients(case: ScoredCase<'_>, observed: ObservedGradients<'_>) -> AccuracyReport {
    let (seed, actual, tracked) = observed;

    let inputs: Vec<_> = case
        .1
        .iter()
        .map(|input| input.iter().map(|&value| f64::from(value)).collect())
        .collect();

    let wide_seed: Vec<_> = seed.iter().map(|&value| f64::from(value)).collect();
    let ideal = super::eval_training::vjp(case.0, (&inputs, case.2), (case.3, &wide_seed));
    let bounds = evaluate(case, Some(seed));

    let (Some(ideal), Some(bounds)) = (ideal, bounds) else {
        return report(OracleStatus::Inconclusive, 0.0);
    };

    let mut status = OracleStatus::Pass;
    let mut ratio = 0.0f64;

    for (slot, tracked) in tracked.iter().enumerate() {
        if !tracked {
            continue;
        }

        if case.0 == "scaled_dot_product_attention"
            && slot == 3
            && super::training_attention::empty(case.2)
        {
            if actual.get(slot).is_none_or(Option::is_some) {
                return report(OracleStatus::Fail, f64::INFINITY);
            }
            continue;
        }

        let (Some(Some(actual)), Some(ideal), Some(bound)) = (
            actual.get(slot),
            ideal.get(slot),
            bounds.gradients.get(slot),
        ) else {
            return report(OracleStatus::Fail, f64::INFINITY);
        };

        let (slot_status, slot_ratio) = score_slots(actual, ideal, bound);
        status = status.combine(slot_status);
        ratio = ratio.max(slot_ratio);
    }

    report(status, ratio)
}
