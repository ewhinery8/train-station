//! Independent interval AD of LogSoftmax→Gather/Mean→Mul→Add→Mean.
//! Frozen comparator preconditions: finite rank2 logits, valid nonignored targets,
//! mean reduction, finite smoothing in [0,1], finite scalar cotangent.
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, normalizer, sum_f32};
use crate::correctness::oracle::training_primitive_bounds::{mean, mean_adjoint};

/// Label-smoothing state of one case: whether it is off, the weight and `1 - weight`.
#[derive(Clone, Copy)]
struct Smoothing {
    unsmoothed: bool,
    smoothing: Interval,
    alpha: Interval,
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (_, inputs, shapes, attributes) = case;
    let words = CrossEntropyWords::decode(attributes).ok()?.0;
    let [rows, classes] = shapes.first()?.as_slice() else {
        return None;
    };
    let (rows, classes) = (*rows, *classes);
    let smoothing = f64::from_bits(words[2]);

    if rows == 0
        || classes == 0
        || rows > (1usize << 24)
        || classes > (1usize << 24)
        || words[0] != 1
        || !smoothing.is_finite()
        || !(0.0..=1.0).contains(&smoothing)
        || inputs[0].iter().any(|value| !value.is_finite())
        || seed.is_some_and(|seed| seed.len() != 1 || !seed[0].is_finite())
    {
        return None;
    }

    let unsmoothed = smoothing == 0.0;
    let smoothing = Interval::point(smoothing).f32();
    let alpha = Interval::point(1.0).sub(smoothing).f32();
    let smoothing = Smoothing {
        unsmoothed,
        smoothing,
        alpha,
    };

    let mut losses = Vec::with_capacity(rows);
    let mut gradient = if seed.is_some() {
        vec![Interval::point(0.0); inputs[0].len()]
    } else {
        Vec::new()
    };

    for row in 0..rows {
        let target_value = *inputs.get(1)?.get(row)?;
        let target = usize::try_from(target_value as i64).ok()?;

        if target >= classes || target_value as i64 == words[1] as i64 {
            return None;
        }

        let values: Vec<_> = inputs[0][row * classes..(row + 1) * classes]
            .iter()
            .map(|&value| f64::from(value))
            .collect();

        let (maximum, denominator) = normalizer(&values);
        let shift = denominator.log();
        let logged: Vec<_> = values
            .iter()
            .map(|&value| {
                Interval::point(value)
                    .sub(Interval::point(maximum))
                    .f32()
                    .sub(shift)
                    .f32()
            })
            .collect();
        losses.push(row_loss(&smoothing, &logged, target));

        if let Some(seed) = seed {
            let lanes = row_gradient(&smoothing, (seed[0], rows), &logged, target);
            gradient[row * classes..(row + 1) * classes].copy_from_slice(&lanes);
        }
    }

    Some(Bounds {
        output: vec![mean(&losses)],
        gradients: if seed.is_some() {
            vec![gradient, vec![Interval::point(0.0); rows]]
        } else {
            Vec::new()
        },
    })
}

/// Negative log-likelihood of the target plus the smoothing term of one row.
fn row_loss(smoothing: &Smoothing, logged: &[Interval], target: usize) -> Interval {
    let Smoothing {
        unsmoothed,
        smoothing,
        alpha,
    } = *smoothing;
    if unsmoothed {
        Interval::point(0.0).sub(logged[target])
    } else {
        let nll = logged[target].mul(Interval::point(0.0).sub(alpha)).f32();
        let smoothed = mean(logged).mul(Interval::point(0.0).sub(smoothing)).f32();
        nll.add(smoothed).f32()
    }
}

/// Input gradient of one row for the scalar `seed` of a mean over `rows` rows.
fn row_gradient(
    smoothing: &Smoothing,
    (seed, rows): (f32, usize),
    logged: &[Interval],
    target: usize,
) -> Vec<Interval> {
    let Smoothing {
        unsmoothed,
        smoothing,
        alpha,
    } = *smoothing;
    let classes = logged.len();
    let row_cotangent = mean_adjoint(Interval::point(f64::from(seed)), rows);

    let selected_cotangent = if unsmoothed {
        Interval::point(0.0).sub(row_cotangent)
    } else {
        row_cotangent.mul(Interval::point(0.0).sub(alpha)).f32()
    };

    let smooth_cotangent = if unsmoothed {
        Interval::point(0.0)
    } else {
        mean_adjoint(
            row_cotangent.mul(Interval::point(0.0).sub(smoothing)).f32(),
            classes,
        )
    };

    let log_cotangents: Vec<_> = (0..classes)
        .map(|class| {
            let nll = if class == target {
                selected_cotangent
            } else {
                Interval::point(0.0)
            };
            if unsmoothed {
                nll
            } else {
                nll.add(smooth_cotangent).f32()
            }
        })
        .collect();
    let total = sum_f32(&log_cotangents);
    (0..classes)
        .map(|class| {
            log_cotangents[class]
                .sub(logged[class].exp().mul(total).f32())
                .f32()
        })
        .collect()
}
