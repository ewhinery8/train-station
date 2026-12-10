//! Stateless normalization scenarios: the shared row-width, affine, nonfinite and epsilon
//! population of `layer_norm` and `rms_norm`, plus the per-operation demand, epsilon, value
//! class, layout, empty, high-rank, seed and refusal rows.
use crate::contract::NormalizationWords;
use crate::correctness::fused_training::Row;

/// One normalization row; `shapes` is the input then the affine operands.
fn row(
    (name, shapes): (&str, Vec<Vec<usize>>),
    (axes, flags, epsilon): (u64, u64, f64),
    (tracking, special): (u8, u8),
) -> Row {
    Row {
        name: name.into(),
        shapes,
        attributes: NormalizationWords([axes, flags, epsilon.to_bits()]).encode(),
        tracking,
        transposed: false,
        special,
        error: false,
    }
}

/// A refusal row: the candidate and the pinned reference both reject it with Shape.
fn refused(mut row: Row) -> Row {
    row.tracking = 0;
    row.error = true;
    row
}

/// The epsilon of the default `rms_norm` method.
const RMS_DEFAULT_EPSILON: f64 = f32::EPSILON as f64;

pub(super) fn norm_rows(layer: bool) -> Vec<Row> {
    let mut rows = Vec::new();
    for (count, width) in [
        (1, 1),
        (3, 7),
        (2, 33),
        (2, 511),
        (2, 512),
        (2, 513),
        (1, 1023),
        (1, 1024),
        (1, 1025),
        (8, 4097),
        (0, 7),
        (3, 0),
    ] {
        rows.push(row(
            (
                &format!("rows{count}_width{width}"),
                vec![vec![count, width]],
            ),
            (1, 0, 1e-5),
            (1, 0),
        ));
    }

    for tracking in if layer {
        vec![1, 2, 4, 7]
    } else {
        vec![1, 2, 3]
    } {
        let mut shapes = vec![vec![3, 17], vec![17]];
        if layer {
            shapes.push(vec![17]);
        }
        rows.push(row(
            (&format!("affine_demand{tracking}"), shapes),
            (1, if layer { 3 } else { 1 }, 1e-5),
            (tracking, 0),
        ));
    }

    for (name, special) in [("nan_input", 5), ("infinite_input", 6)] {
        rows.push(row((name, vec![vec![1, 3]]), (1, 0, 1e-5), (1, special)));
    }

    for (name, special, flags) in [
        ("weight_infinity", 30, 1),
        ("weight_nan", 31, 1),
        ("bias_infinity", 32, 2),
        ("bias_nan", 33, 2),
        ("both_affine_weight_infinity", 30, 3),
    ] {
        if !layer && flags != 1 {
            continue;
        }
        let mut shapes = vec![vec![1, 3]];
        for bit in [1, 2] {
            if flags & bit != 0 {
                shapes.push(vec![3]);
            }
        }
        let tracking = (1 << shapes.len()) - 1;
        rows.push(row((name, shapes), (1, flags, 1e-5), (tracking, special)));
    }

    for (name, special) in [("zero_epsilon_constant", 34), ("zero_epsilon_zeros", 35)] {
        rows.push(row((name, vec![vec![1, 3]]), (1, 0, 0.0), (1, special)));
    }

    let mut strided = row(("strided", vec![vec![3, 17]]), (1, 0, 1e-5), (1, 0));
    strided.transposed = true;
    rows.push(strided);
    rows.push(row(
        ("trailing_two_axes", vec![vec![2, 3, 7]]),
        (2, 0, 1e-5),
        (1, 0),
    ));

    rows.extend(if layer { layer_rows() } else { rms_rows() });

    rows
}

/// Rows whose seeded VJP is not a reference scenario: LibTorch gives a different exact-zero sign
/// or NaN class there, while the forward value agrees and is
/// kept.
pub(super) fn forward_only(family: &str, name: &str) -> bool {
    match family {
        "layer_norm" => matches!(
            name,
            "epsilon_large" | "epsilon_infinity_affine" | "constant_default_epsilon"
        ),
        "rms_norm" => matches!(
            name,
            "epsilon_large" | "epsilon_infinity_weight" | "tiny_values"
        ),
        // The reference's signed zero of an exactly cancelling gradient differs; the forward
        // values are kept.
        "scaled_dot_product_attention" => matches!(name, "single_key" | "value_subnormal"),
        _ => false,
    }
}

/// Layer-norm-only rows: the remaining demand pairs, weight-only and bias-only affine, every
/// epsilon class, value classes, layouts, empty and high-rank shapes, seeds and refusals.
fn layer_rows() -> Vec<Row> {
    let affine = |extent: Vec<usize>, input: Vec<usize>| vec![input, extent.clone(), extent];
    let mut rows = Vec::new();

    for tracking in [3, 5, 6] {
        rows.push(row(
            (
                &format!("affine_demand{tracking}"),
                affine(vec![17], vec![3, 17]),
            ),
            (1, 3, 1e-5),
            (tracking, 0),
        ));
    }

    for (name, flags) in [("weight_only_demand3", 1), ("bias_only_demand3", 2)] {
        rows.push(row(
            (name, vec![vec![3, 17], vec![17]]),
            (1, flags, 1e-5),
            (3, 0),
        ));
    }

    for (name, epsilon) in [
        ("epsilon_negative", -1e-3),
        ("epsilon_negative_zero", -0.0),
        ("epsilon_large", 1e30),
        ("epsilon_nan", f64::NAN),
        ("epsilon_negative_infinity", f64::NEG_INFINITY),
    ] {
        rows.push(row((name, vec![vec![3, 7]]), (1, 0, epsilon), (1, 0)));
    }
    rows.push(row(
        ("epsilon_infinity_affine", affine(vec![7], vec![3, 7])),
        (1, 3, f64::INFINITY),
        (7, 0),
    ));

    for (name, special) in [("tiny_values", 37), ("constant_default_epsilon", 39)] {
        rows.push(row((name, vec![vec![3, 17]]), (1, 0, 1e-5), (1, special)));
    }
    rows.push(row(
        (
            "affine_trailing_two_axes",
            affine(vec![3, 7], vec![2, 3, 7]),
        ),
        (2, 3, 1e-5),
        (7, 0),
    ));
    rows.push(row(
        ("trailing_three_axes", vec![vec![2, 3, 4, 5]]),
        (3, 0, 1e-5),
        (1, 0),
    ));
    rows.push(row(
        (
            "high_rank_affine",
            affine(vec![2, 1, 3], vec![2, 2, 1, 3, 1, 2, 2, 1, 3]),
        ),
        (3, 3, 1e-5),
        (7, 0),
    ));
    rows.push(row(
        ("empty_rows_affine", affine(vec![7], vec![0, 7])),
        (1, 3, 1e-5),
        (7, 0),
    ));
    rows.push(row(
        ("empty_width_affine", affine(vec![0], vec![3, 0])),
        (1, 3, 1e-5),
        (7, 0),
    ));
    let mut strided = row(
        ("strided_affine", affine(vec![17], vec![3, 17])),
        (1, 3, 1e-5),
        (7, 0),
    );
    strided.transposed = true;
    rows.push(strided);
    rows.push(row(
        ("expanded_input_affine", affine(vec![5], vec![4, 5])),
        (1, 3, 1e-5),
        (6, 40),
    ));

    for (name, special) in [("seed_infinity", 20), ("seed_nan", 21)] {
        rows.push(row(
            (name, affine(vec![7], vec![3, 7])),
            (1, 3, 1e-5),
            (7, special),
        ));
    }

    rows.extend(
        [
            row(
                ("refusal_axes_zero", vec![vec![3, 7]]),
                (0, 0, 1e-5),
                (0, 0),
            ),
            row(
                ("refusal_axes_beyond_rank", vec![vec![3, 7]]),
                (3, 0, 1e-5),
                (0, 0),
            ),
        ]
        .map(refused),
    );

    rows
}

/// RMS-norm-only rows: the default epsilon, every epsilon class, value classes, layouts, empty and
/// high-rank shapes with a weight, seeds and refusals. The one weight operand is `[extent]`.
fn rms_rows() -> Vec<Row> {
    let weighted = |extent: Vec<usize>, input: Vec<usize>| vec![input, extent];
    let mut rows = Vec::new();

    // The default method's epsilon, bare and weighted with both demands.
    rows.push(row(
        ("default_epsilon", vec![vec![3, 17]]),
        (1, 0, RMS_DEFAULT_EPSILON),
        (1, 0),
    ));

    for tracking in [1, 2, 3] {
        rows.push(row(
            (
                &format!("default_epsilon_weight_demand{tracking}"),
                weighted(vec![17], vec![3, 17]),
            ),
            (1, 1, RMS_DEFAULT_EPSILON),
            (tracking, 0),
        ));
    }

    for (name, epsilon) in [
        ("epsilon_negative", -1e-3),
        ("epsilon_negative_zero", -0.0),
        ("epsilon_large", 1e30),
        ("epsilon_nan", f64::NAN),
        ("epsilon_negative_infinity", f64::NEG_INFINITY),
    ] {
        rows.push(row((name, vec![vec![3, 7]]), (1, 0, epsilon), (1, 0)));
    }
    rows.push(row(
        ("epsilon_infinity_weight", weighted(vec![7], vec![3, 7])),
        (1, 1, f64::INFINITY),
        (3, 0),
    ));
    rows.push(row(
        ("tiny_values", vec![vec![3, 17]]),
        (1, 0, 1e-5),
        (1, 37),
    ));
    rows.push(row(
        (
            "weight_trailing_two_axes",
            weighted(vec![3, 7], vec![2, 3, 7]),
        ),
        (2, 1, 1e-5),
        (3, 0),
    ));
    rows.push(row(
        ("trailing_three_axes", vec![vec![2, 3, 4, 5]]),
        (3, 0, 1e-5),
        (1, 0),
    ));
    rows.push(row(
        (
            "high_rank_weight",
            weighted(vec![2, 1, 3], vec![2, 2, 1, 3, 1, 2, 2, 1, 3]),
        ),
        (3, 1, 1e-5),
        (3, 0),
    ));
    rows.push(row(
        ("empty_rows_weight", weighted(vec![7], vec![0, 7])),
        (1, 1, 1e-5),
        (3, 0),
    ));
    rows.push(row(
        ("empty_width_weight", weighted(vec![0], vec![3, 0])),
        (1, 1, 1e-5),
        (3, 0),
    ));
    let mut strided = row(
        ("strided_weight", weighted(vec![17], vec![3, 17])),
        (1, 1, 1e-5),
        (3, 0),
    );
    strided.transposed = true;
    rows.push(strided);
    rows.push(row(
        ("expanded_input_weight", weighted(vec![5], vec![4, 5])),
        (1, 1, 1e-5),
        (3, 40),
    ));

    for (name, special) in [("seed_infinity", 20), ("seed_nan", 21)] {
        rows.push(row(
            (name, weighted(vec![7], vec![3, 7])),
            (1, 1, 1e-5),
            (3, special),
        ));
    }

    rows.extend(
        [
            row(
                ("refusal_axes_zero", vec![vec![3, 7]]),
                (0, 0, 1e-5),
                (0, 0),
            ),
            row(
                ("refusal_axes_beyond_rank", vec![vec![3, 7]]),
                (3, 0, 1e-5),
                (0, 0),
            ),
        ]
        .map(refused),
    );

    rows
}

/// The F32 value a normalization row puts at `position` of operand `ordinal` when its special
/// code is one of the value classes owned here; `None` leaves the generic fixture value.
pub(super) fn value(special: u8, ordinal: usize, position: usize) -> Option<f32> {
    if ordinal != 0 {
        return None;
    }
    match special {
        37 => Some(
            f32::from_bits(1 + position as u32 % 5)
                * if position.is_multiple_of(3) {
                    -1.0
                } else {
                    1.0
                },
        ),
        39 => Some(1e38),
        _ => None,
    }
}
