//! Class-weight and probability-target loss, independent of the production kernel.
//!
//! Unweighted class indices stay on the existing index oracle. These forms follow the
//! log-softmax backward used for weights and probability targets. The enclosure is widened
//! because that kernel evaluates canonical `exp`, not libm.

use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::Interval;

pub(super) struct ClassPoint {
    pub(super) output: Vec<f64>,
    pub(super) gradients: Vec<Vec<f64>>,
}

struct Geometry {
    classes: usize,
    spatial: usize,
    rows: usize,
    probability: bool,
}

struct Terms {
    loss: f64,
    gradient: Vec<f64>,
    target_gradient: Vec<f64>,
    weight_gradient: Vec<f64>,
    divisor: f64,
    scale: bool,
}

/// A class weight is a third operand. A probability target shares the logits shape.
pub(super) fn is_extended(shapes: &[Vec<usize>], input_count: usize) -> bool {
    input_count > 2
        || shapes.get(1).is_some_and(|target| {
            shapes
                .first()
                .is_some_and(|logits| !logits.is_empty() && target == logits)
        })
}

/// Relative and absolute slack. F32 covers the typed-row rounding; F64 covers canonical `exp`.
pub(super) fn widen(value: f64, f32_result: bool) -> Interval {
    if !value.is_finite() {
        return Interval::point(value);
    }
    let slack = if f32_result {
        1e-3 * value.abs() + 1e-5
    } else {
        1e-8 * value.abs() + 1e-8
    };
    Interval {
        lo: value - slack,
        hi: value + slack,
    }
}

pub(super) fn point(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    case: ([u64; 3], Option<&[f64]>),
) -> Option<ClassPoint> {
    let (words, seed) = case;
    let source = inputs.first()?;
    let target = inputs.get(1)?;
    let geometry = geometry(shapes.first()?, shapes.get(1)?)?;

    if words[0] > 2 || (geometry.probability && words[1] as i64 >= 0) {
        return None;
    }
    if geometry.probability {
        if target.len() != source.len() {
            return None;
        }
    } else if target.len() != geometry.rows {
        return None;
    }
    if geometry.rows > 0 && source.len() != geometry.rows * geometry.classes {
        return None;
    }
    if inputs.len() == 3 && inputs[2].len() != geometry.classes {
        return None;
    }
    if seed.is_some_and(|seed| seed.len() != if words[0] == 0 { geometry.rows } else { 1 }) {
        return None;
    }

    let smoothing = f64::from_bits(words[2]);
    let smoothing = if smoothing > 0.0 { smoothing } else { 0.0 };
    let weight = inputs.get(2).map(Vec::as_slice);
    let mut rows = Vec::with_capacity(geometry.rows);

    for row in 0..geometry.rows {
        rows.push(row_terms(
            (source, target, weight),
            &geometry,
            (row, words[1] as i64, smoothing),
        )?);
    }

    let divisor = if geometry.probability {
        if geometry.classes == 0 || geometry.rows == 0 {
            f64::NAN
        } else {
            geometry.rows as f64
        }
    } else {
        rows.iter().map(|terms| terms.divisor).sum()
    };

    let mut gradient = vec![0.0; source.len()];
    let mut target_gradient = vec![0.0; target.len()];
    let mut weight_gradient = weight.map(|weight| vec![0.0; weight.len()]);

    for (row, terms) in rows.iter().enumerate() {
        let factor = seed.map(|seed| {
            let value = seed[if words[0] == 0 { row } else { 0 }];
            if words[0] == 1 {
                value / divisor
            } else {
                value
            }
        });

        for (class, value) in terms.gradient.iter().copied().enumerate() {
            let scaled = if terms.scale {
                value * factor.unwrap_or(1.0)
            } else {
                value
            };
            gradient[address(&geometry, row, class)] = scaled;
        }

        let factor = factor.unwrap_or(1.0);
        for (class, value) in terms.target_gradient.iter().copied().enumerate() {
            target_gradient[address(&geometry, row, class)] = value * factor;
        }

        if let Some(weight_gradient) = &mut weight_gradient {
            for (class, value) in terms.weight_gradient.iter().copied().enumerate() {
                weight_gradient[class] += value * factor;
            }
        }
    }

    let losses: Vec<f64> = rows.iter().map(|terms| terms.loss).collect();
    let output = reduce(words[0], &losses, divisor)?;

    let mut gradients = vec![gradient, target_gradient];
    if let Some(weight_gradient) = weight_gradient {
        gradients.push(weight_gradient);
    }

    Some(ClassPoint { output, gradients })
}

pub(super) fn f32_bounds(
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    case: ([u64; 3], Option<&[f32]>),
) -> Option<Bounds> {
    let (words, seed) = case;
    let values: Vec<Vec<f64>> = inputs
        .iter()
        .map(|row| row.iter().copied().map(f64::from).collect())
        .collect();
    let wide: Option<Vec<f64>> = seed.map(|seed| seed.iter().copied().map(f64::from).collect());
    let point = point(&values, shapes, (words, wide.as_deref()))?;

    Some(Bounds {
        output: point
            .output
            .iter()
            .copied()
            .map(|value| widen(value, true))
            .collect(),
        gradients: point
            .gradients
            .iter()
            .map(|slot| {
                slot.iter()
                    .copied()
                    .map(|value| widen(value, true))
                    .collect()
            })
            .collect(),
    })
}

fn geometry(logits: &[usize], target: &[usize]) -> Option<Geometry> {
    if logits.is_empty() {
        return None;
    }

    let classes = logits[usize::from(logits.len() > 1)];
    let spatial = if logits.len() > 2 {
        logits[2..].iter().product()
    } else {
        1
    };
    let rows = if logits.len() <= 1 {
        1
    } else {
        logits[0] * spatial
    };

    (classes != 0 || rows == 0).then_some(Geometry {
        classes,
        spatial,
        rows,
        probability: target == logits,
    })
}

fn address(geometry: &Geometry, row: usize, class: usize) -> usize {
    (row / geometry.spatial * geometry.classes + class) * geometry.spatial + row % geometry.spatial
}

fn reduce(reduction: u64, losses: &[f64], divisor: f64) -> Option<Vec<f64>> {
    match reduction {
        0 => Some(losses.to_vec()),
        1 => Some(vec![losses.iter().sum::<f64>() / divisor]),
        2 => Some(vec![losses.iter().sum()]),
        _ => None,
    }
}

fn row_terms(
    lanes: (&[f64], &[f64], Option<&[f64]>),
    geometry: &Geometry,
    row_state: (usize, i64, f64),
) -> Option<Terms> {
    let (source, target, weight) = lanes;
    let (row, ignored, smoothing) = row_state;
    let values: Vec<f64> = (0..geometry.classes)
        .map(|class| source[address(geometry, row, class)])
        .collect();
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let finite = maximum.is_finite() && values.iter().all(|value| value.is_finite());
    let class_weight = |class: usize| weight.map_or(1.0, |weight| weight[class]);

    if !geometry.probability && target[row] as i64 == ignored {
        return Some(Terms {
            loss: 0.0,
            gradient: vec![if finite { 0.0 } else { f64::NAN }; geometry.classes],
            target_gradient: Vec::new(),
            weight_gradient: Vec::new(),
            divisor: 0.0,
            scale: false,
        });
    }

    if !finite {
        let divisor = if geometry.probability {
            1.0
        } else {
            let class = usize::try_from(target[row] as i64).ok()?;
            if class >= geometry.classes {
                return None;
            }
            class_weight(class)
        };

        return Some(Terms {
            loss: f64::NAN,
            gradient: vec![f64::NAN; geometry.classes],
            target_gradient: if geometry.probability {
                vec![f64::NAN; geometry.classes]
            } else {
                Vec::new()
            },
            weight_gradient: if geometry.probability {
                vec![f64::NAN; geometry.classes]
            } else {
                Vec::new()
            },
            divisor,
            scale: false,
        });
    }

    finite_row(&values, (target, geometry, (row, smoothing)), class_weight)
}

fn finite_row(
    values: &[f64],
    case: (&[f64], &Geometry, (usize, f64)),
    class_weight: impl Fn(usize) -> f64,
) -> Option<Terms> {
    let (target, geometry, (row, smoothing)) = case;
    let denominator: f64 = values
        .iter()
        .map(|value| (value - values_max(values)).exp())
        .sum();
    let maximum = values_max(values);
    let probability = |class: usize| (values[class] - maximum).exp() / denominator;
    let log_probability = |class: usize| values[class] - maximum - denominator.ln();
    let alpha = if smoothing > 0.0 {
        1.0 - smoothing
    } else {
        1.0
    };
    let beta = if smoothing > 0.0 {
        smoothing / geometry.classes as f64
    } else {
        0.0
    };

    if geometry.probability {
        return Some(probability_row(
            target,
            (geometry, row, (alpha, beta, smoothing)),
            (probability, log_probability, &class_weight),
        ));
    }

    let class = usize::try_from(target[row] as i64).ok()?;
    if class >= geometry.classes {
        return None;
    }

    Some(index_row(
        class,
        (geometry.classes, (alpha, beta, smoothing)),
        (probability, log_probability, &class_weight),
    ))
}

fn values_max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn index_row(
    class: usize,
    shape: (usize, (f64, f64, f64)),
    maps: (
        impl Fn(usize) -> f64,
        impl Fn(usize) -> f64,
        &impl Fn(usize) -> f64,
    ),
) -> Terms {
    let (classes, weights) = shape;
    let (probability, log_probability, class_weight) = maps;
    let (alpha, beta, smoothing) = weights;

    let nll = -(class_weight(class) * log_probability(class));
    let smooth = if smoothing > 0.0 {
        -(0..classes)
            .map(|lane| class_weight(lane) * log_probability(lane))
            .sum::<f64>()
    } else {
        0.0
    };
    let loss = if smoothing > 0.0 {
        alpha * nll + beta * smooth
    } else {
        nll
    };
    let total_weight: f64 = (0..classes).map(class_weight).sum();
    let scale = alpha * class_weight(class) + beta * total_weight;
    let gradient = (0..classes)
        .map(|lane| {
            let one_hot = if lane == class {
                alpha * class_weight(class)
            } else {
                0.0
            };
            probability(lane) * scale - (one_hot + beta * class_weight(lane))
        })
        .collect();

    Terms {
        loss,
        gradient,
        target_gradient: Vec::new(),
        weight_gradient: Vec::new(),
        divisor: class_weight(class),
        scale: true,
    }
}

fn probability_row(
    target: &[f64],
    place: (&Geometry, usize, (f64, f64, f64)),
    maps: (
        impl Fn(usize) -> f64,
        impl Fn(usize) -> f64,
        &impl Fn(usize) -> f64,
    ),
) -> Terms {
    let (geometry, row, weights) = place;
    let (probability, log_probability, class_weight) = maps;
    let (alpha, beta, smoothing) = weights;

    let adjusted = |class: usize| {
        let value = target[address(geometry, row, class)];
        if smoothing > 0.0 {
            value * alpha + beta
        } else {
            value
        }
    };
    let scale: f64 = (0..geometry.classes)
        .map(|class| adjusted(class) * class_weight(class))
        .sum();
    let loss = -(0..geometry.classes)
        .map(|class| adjusted(class) * class_weight(class) * log_probability(class))
        .sum::<f64>();
    let gradient = (0..geometry.classes)
        .map(|class| probability(class) * scale - adjusted(class) * class_weight(class))
        .collect();
    let target_gradient = (0..geometry.classes)
        .map(|class| -log_probability(class) * class_weight(class) * alpha)
        .collect();
    let weight_gradient = (0..geometry.classes)
        .map(|class| -log_probability(class) * adjusted(class))
        .collect();

    Terms {
        loss,
        gradient,
        target_gradient,
        weight_gradient,
        divisor: 1.0,
        scale: true,
    }
}
