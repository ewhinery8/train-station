//! Stateless class-index cross-entropy scenarios: every reduction and
//! smoothing pairing through the default and explicit options, ignored indices, empty and
//! zero-class forms, high-rank spatial inputs, strided and expanded logits, value classes,
//! and signed and nonfinite seeds. The refusals (a target that keeps the class axis or drops
//! the batch, smoothing above one, an out-of-range class index) have no scenario because the
//! pinned reference's exception is not typed; the core tests own them.
use crate::contract::CrossEntropyWords;
use crate::correctness::fused_training::Row;

/// The default ignored index.
const IGNORE: i64 = -100;

/// One cross-entropy row over `[logits, target]` shapes.
fn row(
    (name, logits, target): (&str, &[usize], &[usize]),
    (reduction, ignore, smoothing): (u64, i64, f64),
    special: u8,
) -> Row {
    Row {
        name: name.into(),
        shapes: vec![logits.to_vec(), target.to_vec()],
        attributes: CrossEntropyWords([reduction, ignore as u64, smoothing.to_bits()]).encode(),
        tracking: 1,
        transposed: false,
        special,
        error: false,
    }
}

pub(super) fn rows() -> Vec<Row> {
    let mut rows = Vec::new();

    // Every reduction and smoothing pairing at one width; the default pairing makes the call
    // through the default method.
    for (reduction, smoothing) in [
        (1, 0.0f64),
        (2, 0.0),
        (0, 0.2),
        (0, 1.0),
        (1, 1.0),
        (2, 0.2),
        (1, 0.5),
        (1, 1e-9),
    ] {
        rows.push(row(
            (
                &format!("options_reduction{reduction}_smooth{smoothing}"),
                &[3, 7],
                &[3],
            ),
            (reduction, IGNORE, smoothing),
            0,
        ));
    }

    // Smoothing that takes the unsmoothed branch: zero of either sign, negative and NaN.
    for (name, smoothing) in [
        ("smoothing_negative_zero", -0.0),
        ("smoothing_negative", -0.1),
        ("smoothing_nan", f64::NAN),
    ] {
        rows.push(row((name, &[3, 7], &[3]), (1, IGNORE, smoothing), 0));
    }

    // An ignored index inside the class range and at the extreme, with smoothing and without.
    for (name, ignore, smoothing) in [
        ("ignore_in_range", 2, 0.0),
        ("ignore_in_range_smoothed", 2, 0.2),
        ("ignore_extreme", i64::MAX, 0.2),
        ("ignore_zero", 0, 0.0),
    ] {
        rows.push(row((name, &[4, 7], &[4]), (0, ignore, smoothing), 0));
    }

    // Shapes: high-rank spatial inputs, single class, empty and zero-class forms.
    for (name, logits, target, reduction, smoothing) in [
        (
            "spatial_rank4_none",
            &[2, 5, 3, 2][..],
            &[2, 3, 2][..],
            0,
            0.2,
        ),
        ("spatial_rank4_sum", &[2, 5, 3, 2], &[2, 3, 2], 2, 0.0),
        ("single_class", &[3, 1], &[3], 1, 0.3),
        ("rank_one_none", &[5], &[], 0, 0.0),
        ("empty_spatial", &[2, 7, 0], &[2, 0], 1, 0.0),
        ("empty_batch_none", &[0, 7], &[0], 0, 0.2),
        ("empty_batch_sum", &[0, 7], &[0], 2, 0.0),
    ] {
        rows.push(row(
            (name, logits, target),
            (reduction, IGNORE, smoothing),
            0,
        ));
    }

    // No classes: only ignored targets can address them (no smoothing, whose weight is s / 0).
    for (name, logits, target, reduction) in [
        ("zero_classes_none", &[2, 0][..], &[2][..], 0),
        ("zero_classes_sum", &[2, 0], &[2], 2),
    ] {
        rows.push(row((name, logits, target), (reduction, IGNORE, 0.0), 4));
    }

    // Strided logits: transposed and stride-zero expanded.
    let mut strided = row(("strided_logits", &[3, 7], &[3]), (1, IGNORE, 0.2), 0);
    strided.transposed = true;
    rows.push(strided);
    rows.push(row(
        ("expanded_logits", &[3, 7], &[3]),
        (1, IGNORE, 0.2),
        40,
    ));

    // Value classes through the logits.
    rows.push(row(
        ("subnormal_logits", &[3, 7], &[3]),
        (1, IGNORE, 0.0),
        37,
    ));

    // Seeds over per-row and reduced losses, smoothed.
    for (name, reduction, special) in [
        ("none_seed_infinity_smoothed", 0, 20),
        ("none_seed_nan_smoothed", 0, 21),
        ("none_seed_negative_zero_smoothed", 0, 22),
        ("none_seed_subnormal_smoothed", 0, 23),
        ("sum_seed_nan_smoothed", 2, 21),
        ("sum_seed_subnormal_smoothed", 2, 23),
    ] {
        rows.push(row(
            (name, &[3, 7], &[3]),
            (reduction, IGNORE, 0.2),
            special,
        ));
    }

    rows
}
