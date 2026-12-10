//! Stateless scaled-dot-product attention scenarios: the default method and
//! explicit options (scale classes, causal over square and rectangular scores), Boolean and F32
//! masks of every broadcast shape and value class, nonfinite query/key/value, wide depth and
//! values, long key sequences, strided and expanded queries, signed and nonfinite seeds, and the
//! empty boundary with broadcast batches. Not kept, because the pinned reference's exceptions are
//! not typed (refusals: contraction, key/value length, rank-one query, mask extent and rank,
//! causal with a mask) or the interval oracle cannot bound an infinite operand (query NaN and
//! +-Inf, key +Inf, value +-Inf; the reference comparison itself agreed); the core tests own them.
use crate::contract::AttentionWords;
use crate::correctness::fused_training::Row;

/// One attention row over `[query, key, value (, mask)]` shapes.
fn row(
    (name, shapes): (&str, &[&[usize]]),
    (flags, mask, scale): (u64, u64, f64),
    (tracking, special): (u8, u8),
) -> Row {
    Row {
        name: name.into(),
        shapes: shapes.iter().map(|shape| shape.to_vec()).collect(),
        attributes: AttentionWords([flags, mask, scale.to_bits()]).encode(),
        tracking,
        transposed: false,
        special,
        error: false,
    }
}

/// The F32 value a row puts at `position` of operand `ordinal` when its special code is one of
/// the classes owned here; `columns` is the operand's last extent. `None` keeps the generic
/// fixture value.
pub(super) fn value(
    special: u8,
    (ordinal, position): (usize, usize),
    columns: usize,
) -> Option<f32> {
    let row = position / columns.max(1);
    match (special, ordinal) {
        (50, 1) if position == 1 => Some(f32::NAN),
        (51, 1) if position == 0 => Some(f32::INFINITY),
        (52, 2) if position == 1 => Some(f32::NAN),
        (53, 2) if position == 0 => Some(f32::INFINITY),
        (54, 2) if position == 0 => Some(f32::NEG_INFINITY),
        (55, 3) if position.is_multiple_of(3) => Some(f32::NEG_INFINITY),
        (56, 3) if row == 1 => Some(f32::NEG_INFINITY),
        (57, 3) if position == 0 => Some(f32::INFINITY),
        (58, 3) if position == 0 => Some(f32::NAN),
        (59, 3) if position == 2 => Some(-1e30),
        (61, 3) => Some(f32::NEG_INFINITY),
        (63, 2) => Some(f32::from_bits(1 + position as u32 % 7)),
        (64, 0 | 1) => Some(0.5),
        _ => None,
    }
}

/// Whether a Boolean mask element participates under a row's special code.
pub(super) fn allowed(special: u8, position: usize, columns: usize) -> bool {
    match special {
        8 | 9 => false,
        60 => position / columns.max(1) != 1,
        _ => position % 3 != 1,
    }
}

pub(super) fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    let plain: [&[usize]; 3] = [&[3, 5], &[7, 5], &[7, 4]];
    let batched: [&[usize]; 3] = [&[2, 3, 5], &[1, 7, 5], &[7, 4]];
    let rank4: [&[usize]; 3] = [&[2, 2, 3, 5], &[2, 1, 7, 5], &[1, 7, 4]];

    // The default method (no mask, default scale, not causal) over each rank, and long keys.
    for (name, shapes) in [
        ("default_call", &plain[..]),
        ("default_call_batched", &batched),
        ("default_call_rank4", &rank4),
        ("default_call_keys2049", &[&[2, 3], &[2049, 3], &[2049, 2]]),
        ("wide_depth", &[&[3, 130], &[7, 130], &[7, 3]]),
        ("wide_values", &[&[3, 5], &[7, 5], &[7, 130]]),
        ("single_key", &[&[5, 3], &[1, 3], &[1, 4]]),
    ] {
        rows.push(row((name, shapes), (0, 0, 0.0), (7, 0)));
    }

    // Explicit scale classes (flag 2) and causal (flag 1) over square and rectangular scores.
    for (name, flags, scale) in [
        ("scale_negative", 2, -0.5),
        ("scale_zero", 2, 0.0),
        ("scale_tiny", 2, 1e-40),
        ("scale_large", 2, 8.0),
        ("causal_default_scale", 1, 0.0),
        ("causal_scale_half", 3, 0.5),
    ] {
        rows.push(row((name, &plain), (flags, 0, scale), (7, 0)));
    }

    for (name, shapes) in [
        ("causal_wide_queries", &[&[5, 3][..], &[3, 3], &[3, 2]]),
        ("causal_wide_keys", &[&[3, 3], &[5, 3], &[5, 2]]),
        ("causal_long_keys", &[&[4, 3], &[1025, 3], &[1025, 2]]),
        ("causal_batched", &batched),
    ] {
        rows.push(row((name, shapes), (1, 0, 0.0), (7, 0)));
    }

    // Masks of every broadcast shape, Boolean (kind 1) and F32 (kind 2).
    for (suffix, mask, prefix) in [
        ("full", &[3, 7][..], false),
        ("row", &[7], false),
        ("column", &[3, 1], false),
        ("single", &[1], false),
        ("scalar", &[], false),
        ("batch_row", &[2, 1, 7], true),
        ("batch_full", &[2, 3, 7], true),
    ] {
        for (kind, tracking) in [(1, 7), (2, 15)] {
            let base = if prefix { &batched } else { &plain };
            let mut shapes = base.to_vec();
            shapes.push(mask);
            let family = if kind == 1 { "bool" } else { "float" };
            rows.push(row(
                (&format!("{family}_mask_{suffix}"), &shapes),
                (0, kind, 0.0),
                (tracking, 0),
            ));
        }
    }

    // Mask value classes: Boolean rows all false, F32 infinities, a NaN and a large finite.
    for (name, kind, tracking, special) in [
        ("bool_mask_row_all_false", 1, 7, 60),
        ("float_mask_negative_infinity_pattern", 2, 15, 55),
        ("float_mask_row_negative_infinity", 2, 15, 56),
        ("float_mask_all_negative_infinity", 2, 15, 61),
        ("float_mask_positive_infinity", 2, 15, 57),
        ("float_mask_nan", 2, 15, 58),
        ("float_mask_large_negative", 2, 15, 59),
    ] {
        let mut shapes = plain.to_vec();
        shapes.push(&[3, 7]);
        rows.push(row((name, &shapes), (0, kind, 0.0), (tracking, special)));
    }

    // Nonfinite and extreme operands under the default scale.
    for (name, special) in [
        ("key_nan", 50),
        ("value_nan", 52),
        ("value_subnormal", 63),
        ("query_huge", 1),
    ] {
        rows.push(row((name, &plain), (0, 0, 0.0), (7, special)));
    }

    // Every score ties exactly across a long key sequence.
    rows.push(row(
        ("tied_scores_keys1025", &[&[2, 5], &[1025, 5], &[1025, 3]]),
        (0, 0, 0.0),
        (7, 64),
    ));

    // Strided queries: transposed and stride-zero expanded.
    let mut transposed = row(("strided_query", &plain), (0, 0, 0.0), (7, 0));
    transposed.transposed = true;
    rows.push(transposed);
    rows.push(row(("expanded_query", &plain), (0, 0, 0.0), (7, 40)));

    // Signed and nonfinite seeds over the default call and a float mask.
    for (name, special) in [
        ("seed_infinity", 20),
        ("seed_nan", 21),
        ("seed_negative_zero", 22),
        ("seed_subnormal", 23),
    ] {
        rows.push(row((name, &plain), (0, 0, 0.0), (7, special)));
    }

    // A signed and a nonfinite seed through a float mask (the subnormal seed is not kept).
    for (name, special) in [
        ("seed_infinity", 20),
        ("seed_nan", 21),
        ("seed_negative_zero", 22),
    ] {
        let mut shapes = plain.to_vec();
        shapes.push(&[3, 7]);
        rows.push(row(
            (&format!("float_mask_{name}"), &shapes),
            (0, 2, 0.0),
            (15, special),
        ));
    }

    // The empty boundary with batches that broadcast against the query.
    for (name, shapes) in [
        ("empty_keys_batched", &[&[3, 5][..], &[2, 0, 5], &[2, 0, 4]]),
        ("empty_queries_batched", &[&[2, 0, 5], &[1, 7, 5], &[7, 4]]),
        (
            "empty_values_batched",
            &[&[2, 3, 5], &[2, 7, 5], &[2, 7, 0]],
        ),
    ] {
        rows.push(row((name, shapes), (0, 0, 0.0), (7, 0)));
    }

    rows
}
