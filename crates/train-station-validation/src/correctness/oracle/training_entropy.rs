//! Outward class-loss and direct-gradient enclosure; no ideal-relative shortcut near zero.
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, normalizer, sum_f32};

/// Row-major `[batch, class, spatial...]` addressing of one class lane.
struct ClassLayout {
    classes: usize,
    spatial: usize,
}

impl ClassLayout {
    fn address(&self, row: usize, class: usize) -> usize {
        (row / self.spatial * self.classes + class) * self.spatial + row % self.spatial
    }
}

/// Reduction mode, valid-row count and label-smoothing weights of one case.
struct Loss {
    reduction: u64,
    valid: usize,
    smoothed: bool,
    alpha: Interval,
    beta: Interval,
}

/// One non-ignored, normalizable row with its log-softmax lanes.
#[derive(Clone, Copy)]
struct LoggedRow<'a> {
    target: usize,
    values: &'a [f64],
    maximum: f64,
    denominator: Interval,
    logged: &'a [Interval],
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (_, inputs, shapes, attributes) = case;
    if super::cross_entropy_forms::is_extended(shapes, inputs.len()) {
        let words = CrossEntropyWords::decode(attributes).ok()?.0;
        return super::cross_entropy_forms::f32_bounds(inputs, shapes, (words, seed));
    }

    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let shape = shapes.first()?;
    let classes = *shape.get(usize::from(shape.len() > 1))?;
    let targets = inputs.get(1)?;
    let rows = targets.len();

    if rows > (1usize << 53) || classes > (1usize << 53) {
        return None;
    }

    let spatial: usize = if shape.len() > 2 {
        shape[2..].iter().product()
    } else {
        1
    };
    let layout = ClassLayout { classes, spatial };

    let smoothing = f64::from_bits(words[2]);
    let smoothed = smoothing > 0.0;
    let (alpha, beta) = smoothing_weights(smoothing, classes);
    let ignored = words[1] as i64;
    let valid = targets
        .iter()
        .filter(|&&target| target as i64 != ignored)
        .count();

    let loss = Loss {
        reduction: words[0],
        valid,
        smoothed,
        alpha,
        beta,
    };

    let mut nll = vec![Interval::point(0.0); rows];
    let mut smooth = nll.clone();
    let mut gradient = vec![Interval::point(0.0); inputs[0].len()];

    for row in 0..rows {
        let values: Vec<_> = (0..classes)
            .map(|class| f64::from(inputs[0][layout.address(row, class)]))
            .collect();
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let normalizable = maximum.is_finite() && values.iter().all(|value| !value.is_nan());

        if targets[row] as i64 == ignored {
            if !normalizable {
                for class in 0..classes {
                    gradient[layout.address(row, class)] = Interval::point(f64::NAN);
                }
            }
            continue;
        }

        let target = usize::try_from(targets[row] as i64).ok()?;
        if target >= classes {
            return None;
        }

        if !normalizable {
            nll[row] = Interval::point(f64::NAN);
            smooth[row] = nll[row];
            for class in 0..classes {
                gradient[layout.address(row, class)] = nll[row];
            }
            continue;
        }

        let (maximum, denominator) = normalizer(&values);
        let logged = logged_lanes(&values, maximum, denominator);
        nll[row] = Interval::point(0.0).sub(logged[target]);

        if smoothed {
            smooth[row] = Interval::point(0.0).sub(sum_f32(&logged));
        }

        if let Some(seed) = seed {
            let source_seed = seed[if loss.reduction == 0 { row } else { 0 }];
            let lane = LoggedRow {
                target,
                values: &values,
                maximum,
                denominator,
                logged: &logged,
            };

            for (class, lane_gradient) in seeded_gradient(&loss, &lane, source_seed)
                .into_iter()
                .enumerate()
            {
                gradient[layout.address(row, class)] = lane_gradient;
            }
        }
    }

    Some(Bounds {
        output: reduced_output(&loss, nll, smooth),
        gradients: vec![gradient, vec![Interval::point(0.0); targets.len()]],
    })
}

/// Label-smoothing weights `(alpha, beta)`; `(1, 0)` when smoothing is off.
fn smoothing_weights(smoothing: f64, classes: usize) -> (Interval, Interval) {
    if smoothing > 0.0 {
        (
            Interval::point(1.0).sub(Interval::point(smoothing)).f32(),
            Interval::point(smoothing)
                .div(Interval::point(classes as f64))
                .f32(),
        )
    } else {
        (Interval::point(1.0), Interval::point(0.0))
    }
}

/// Shifted log-softmax lanes `(value - maximum) - log(denominator)`, each rounded to `f32`.
fn logged_lanes(values: &[f64], maximum: f64, denominator: Interval) -> Vec<Interval> {
    let shift = denominator.log();

    values
        .iter()
        .map(|&value| {
            Interval::point(value)
                .sub(Interval::point(maximum))
                .f32()
                .sub(shift)
                .f32()
        })
        .collect()
}

/// Per-class input gradient of one row for the incoming `source_seed`.
fn seeded_gradient(loss: &Loss, row: &LoggedRow<'_>, source_seed: f32) -> Vec<Interval> {
    let LoggedRow {
        target,
        values,
        maximum,
        denominator,
        logged,
    } = *row;
    let (alpha, beta, smoothed) = (loss.alpha, loss.beta, loss.smoothed);

    let scale = if loss.reduction == 1 {
        Interval::point(f64::from(source_seed))
            .div(Interval::point(loss.valid as f64))
            .f32()
    } else {
        Interval::point(f64::from(source_seed))
    };

    let contributions = underflowed_contributions(loss, row, source_seed, scale);
    let contribution_total = contributions.as_ref().map(|values| sum_f32(values));

    let mut lanes = Vec::with_capacity(values.len());
    for class in 0..values.len() {
        let probability = Interval::point(values[class])
            .sub(Interval::point(maximum))
            .f32()
            .exp()
            .div(denominator)
            .f32();

        let expected = if class == target {
            alpha.add(beta).f32()
        } else {
            beta
        };

        lanes.push(if !source_seed.is_finite() {
            // IEEE source-order NLL/log-softmax: target is always NaN;
            // every smoothed nonfinite-seed row is NaN. Other unsmoothed
            // lanes need an independently proven zero/positive exponential.
            if smoothed
                || source_seed.is_nan()
                || class == target
                || logged[class].hi < f64::from(-103.972_084f32)
            {
                Interval::point(f64::NAN)
            } else if logged[class].exp().lo > 0.0 {
                Interval::point(f64::INFINITY.copysign(f64::from(source_seed)))
            } else {
                Interval {
                    lo: f64::NEG_INFINITY,
                    hi: f64::INFINITY,
                }
            }
        } else if let (Some(contributions), Some(total)) = (&contributions, contribution_total) {
            contributions[class]
                .sub(logged[class].exp().mul(total).f32())
                .f32()
        } else {
            probability.sub(expected).f32().mul(scale).f32()
        });
    }

    lanes
}

/// Exact per-class contributions when the scaled seed underflows to a zero-like value.
fn underflowed_contributions(
    loss: &Loss,
    row: &LoggedRow<'_>,
    source_seed: f32,
    scale: Interval,
) -> Option<Vec<Interval>> {
    let (alpha, beta, smoothed) = (loss.alpha, loss.beta, loss.smoothed);
    let underflowed_scale = scale.lo >= -f64::from(f32::from_bits(1)) * 0.5
        && scale.hi <= f64::from(f32::from_bits(1)) * 0.5;

    if source_seed.is_finite() && (source_seed == 0.0 || underflowed_scale) {
        let average = |value: Interval| {
            if loss.reduction == 1 {
                value.div(Interval::point(loss.valid as f64)).f32()
            } else {
                value
            }
        };

        let seed = Interval::point(f64::from(source_seed));
        let nll = average(if smoothed {
            seed.mul(alpha).f32()
        } else {
            seed
        });
        let smooth = if smoothed {
            average(seed.mul(beta).f32())
        } else {
            Interval::point(0.0)
        };

        Some(
            (0..row.values.len())
                .map(|class| {
                    let nll = if class == row.target {
                        Interval::point(0.0).sub(nll)
                    } else {
                        Interval::point(0.0)
                    };
                    if smoothed { nll.sub(smooth).f32() } else { nll }
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    }
}

/// Per-row or reduced output combining the NLL and smoothing terms.
fn reduced_output(loss: &Loss, nll: Vec<Interval>, smooth: Vec<Interval>) -> Vec<Interval> {
    let (alpha, beta, smoothed) = (loss.alpha, loss.beta, loss.smoothed);
    let combine = |nll: Interval, smooth: Interval| {
        if smoothed {
            alpha.mul(nll).f32().add(beta.mul(smooth).f32()).f32()
        } else {
            nll
        }
    };

    if loss.reduction == 0 {
        nll.into_iter()
            .zip(smooth)
            .map(|(nll, smooth)| combine(nll, smooth))
            .collect()
    } else {
        let mut nll = sum_f32(&nll);
        let mut smooth = sum_f32(&smooth);

        if loss.reduction == 1 {
            nll = nll.div(Interval::point(loss.valid as f64)).f32();
            smooth = smooth.div(Interval::point(loss.valid as f64)).f32();
        }

        vec![combine(nll, smooth)]
    }
}
