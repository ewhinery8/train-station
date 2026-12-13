//! Independent interval AD for the finite norm primitive comparator graph.
//! Mean uses Float T, Double T/n, Float publication; its VJP multiplies by
//! Float(1.0Double/n). Square and Rsqrt local VJP orders follow their public
//! contracts, independently composed here. No fused normalization state is reused.
use crate::contract::NormalizationWords;
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, points, sum_f32};
use crate::correctness::oracle::training_primitive_bounds::{mean, mean_adjoint};

/// Row layout and scale/shift flags of one norm case.
struct NormShape {
    extent: usize,
    epsilon: f64,
    layer: bool,
    weight: bool,
    bias: bool,
}

/// One row's forward intermediates that the reverse pass reuses.
struct NormalizedRow {
    centered: Vec<Interval>,
    normalized: Vec<Interval>,
    argument: Interval,
    reciprocal_root: Interval,
}

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    let (family, inputs, _, attributes) = case;
    let words = NormalizationWords::decode(attributes).ok()?.0;
    let (rows, extent, epsilon) = comparator_geometry(case, seed, words)?;

    let shape = NormShape {
        extent,
        epsilon,
        layer: family == "layer_norm_primitives",
        weight: words[1] & 1 != 0,
        bias: words[1] & 2 != 0,
    };

    let (weight, bias) = (shape.weight, shape.bias);
    let point = |value: f32| Interval::point(f64::from(value));

    let mut output = vec![Interval::point(0.0); inputs[0].len()];
    let mut gradients: Vec<_> = if seed.is_some() {
        inputs
            .iter()
            .map(|input| vec![Interval::point(0.0); input.len()])
            .collect()
    } else {
        Vec::new()
    };
    let mut parameters: Vec<Vec<Vec<Interval>>> = if seed.is_some() {
        (1..inputs.len())
            .map(|_| (0..extent).map(|_| Vec::with_capacity(rows)).collect())
            .collect()
    } else {
        Vec::new()
    };

    for row in 0..rows {
        let forward = normalize_row(&inputs[0][row * extent..(row + 1) * extent], &shape);
        let mut cotangents = Vec::with_capacity(extent);

        for column in 0..extent {
            let index = row * extent + column;
            let mut value = forward.normalized[column];
            if weight {
                value = value.mul(point(inputs[1][column])).f32();
            }
            if bias {
                value = value
                    .add(point(inputs[1 + usize::from(weight)][column]))
                    .f32();
            }

            output[index] = value;

            if let Some(seed) = seed {
                let incoming = point(seed[index]);
                cotangents.push(if weight {
                    incoming.mul(point(inputs[1][column])).f32()
                } else {
                    incoming
                });
                if weight {
                    parameters[0][column].push(incoming.mul(forward.normalized[column]).f32());
                }
                if bias {
                    parameters[usize::from(weight)][column].push(incoming);
                }
            }
        }

        if seed.is_some() {
            let input_gradient = row_input_gradient(&forward, &cotangents, &shape);
            gradients[0][row * extent..(row + 1) * extent].copy_from_slice(&input_gradient);
        }
    }

    if seed.is_some() {
        for (slot, columns) in parameters.iter().enumerate() {
            for (column, values) in columns.iter().enumerate() {
                gradients[slot + 1][column] = sum_f32(values);
            }
        }
    }

    Some(Bounds { output, gradients })
}

/// Rows, normalized extent and epsilon, or `None` outside the frozen comparator domain.
fn comparator_geometry(
    case: ScoredCase<'_>,
    seed: Option<&[f32]>,
    words: [u64; 3],
) -> Option<(usize, usize, f64)> {
    let (_, inputs, shapes, _) = case;
    let shape = shapes.first()?;
    let rank = usize::try_from(words[0]).ok()?;

    if rank == 0 || rank > shape.len() {
        return None;
    }

    let extent: usize = shape[shape.len() - rank..].iter().product();
    let rows: usize = shape[..shape.len() - rank].iter().product();
    let epsilon = f64::from_bits(words[2]);

    if extent == 0
        || rows == 0
        || extent > (1usize << 24)
        || rows > (1usize << 24)
        || !(epsilon as f32 > 0.0 && (epsilon as f32).is_finite() && epsilon.is_finite())
        || inputs.iter().flatten().any(|value| !value.is_finite())
        || seed.is_some_and(|seed| seed.iter().any(|value| !value.is_finite()))
    {
        return None;
    }

    Some((rows, extent, epsilon))
}

/// Forward stage of one row: center, square, mean, `1/sqrt(mean + epsilon)`, scale.
fn normalize_row(source: &[f32], shape: &NormShape) -> NormalizedRow {
    let (layer, epsilon) = (shape.layer, shape.epsilon);
    let source = points(source);

    let center = if layer {
        mean(&source)
    } else {
        Interval::point(0.0)
    };

    let centered: Vec<_> = source
        .iter()
        .map(|&value| {
            if layer {
                value.sub(center).f32()
            } else {
                value
            }
        })
        .collect();

    let squares: Vec<_> = centered
        .iter()
        .map(|&value| value.mul(value).f32())
        .collect();

    let argument = mean(&squares).add(Interval::point(epsilon).f32()).f32();
    let root = argument.sqrt().f32();
    let reciprocal_root = Interval::point(1.0).div(root).f32();

    let normalized: Vec<_> = centered
        .iter()
        .map(|&value| value.mul(reciprocal_root).f32())
        .collect();

    NormalizedRow {
        centered,
        normalized,
        argument,
        reciprocal_root,
    }
}

/// Reverse stage of one row: input gradient from the weighted output cotangents.
fn row_input_gradient(
    forward: &NormalizedRow,
    cotangents: &[Interval],
    shape: &NormShape,
) -> Vec<Interval> {
    let NormalizedRow {
        centered,
        argument,
        reciprocal_root,
        ..
    } = forward;
    let (argument, reciprocal_root) = (*argument, *reciprocal_root);
    let (extent, layer) = (shape.extent, shape.layer);

    let reciprocal_terms: Vec<_> = cotangents
        .iter()
        .zip(centered)
        .map(|(&cotangent, &value)| cotangent.mul(value).f32())
        .collect();
    let reciprocal_cotangent = sum_f32(&reciprocal_terms);

    // RsqrtVjpBody: ((-0.5*gy)/|x|)/sqrt(x) for a normal result (x > 0 here), every Float
    // rounding retained.
    let argument_cotangent = Interval::point(-0.5)
        .mul(reciprocal_cotangent)
        .f32()
        .div(argument)
        .f32()
        .div(argument.sqrt().f32())
        .f32();

    let square_cotangent = mean_adjoint(argument_cotangent, extent);
    let centered_cotangents: Vec<_> = cotangents
        .iter()
        .zip(centered)
        .map(|(&cotangent, &value)| {
            let direct = cotangent.mul(reciprocal_root).f32();
            let square = square_cotangent
                .mul(value.mul(Interval::point(2.0)).f32())
                .f32();
            direct.add(square).f32()
        })
        .collect();

    let mean_cotangent = if layer {
        let negated: Vec<_> = centered_cotangents
            .iter()
            .map(|&value| Interval::point(0.0).sub(value))
            .collect();
        mean_adjoint(sum_f32(&negated), extent)
    } else {
        Interval::point(0.0)
    };

    (0..extent)
        .map(|column| {
            if layer {
                centered_cotangents[column].add(mean_cotangent).f32()
            } else {
                centered_cotangents[column]
            }
        })
        .collect()
}
