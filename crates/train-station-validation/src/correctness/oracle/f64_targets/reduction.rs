//! Targets of the full-reduce sum and the `matmul` dot products, from exact accumulation.

use super::{NonFinite, Target, WideOperand};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::MatmulGeometry;

/// Class of a sum of terms with infinities and NaNs present, if any.
fn sum_class(values: &[f64]) -> Option<NonFinite> {
    let mut positive = false;
    let mut negative = false;

    for &value in values {
        if value.is_nan() {
            return Some(NonFinite::Nan);
        }
        positive |= value == f64::INFINITY;
        negative |= value == f64::NEG_INFINITY;
    }

    match (positive, negative) {
        (true, true) => Some(NonFinite::Nan),
        (true, false) => Some(NonFinite::PosInf),
        (false, true) => Some(NonFinite::NegInf),
        _ => None,
    }
}

fn abs_total(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = DoubleDouble::zero();

    for value in values {
        total = total.add_f64(value.abs());
    }

    total.value()
}

/// Target of a full-reduce sum.
pub(crate) fn sum_target(operand: &WideOperand) -> Target {
    if let Some(class) = sum_class(&operand.values) {
        return Target::Class(class);
    }
    if operand.values.is_empty() {
        return Target::Bits(0.0f64.to_bits());
    }

    let mut exact = DoubleDouble::zero();

    for &value in &operand.values {
        exact = exact.add_f64(value);
    }

    Target::Bounded {
        exact,
        abs_sum: abs_total(operand.values.iter().copied()),
        depth: train_station::canonical_sum_depth_f64(operand.values.len()),
        f32_depth: 0,
    }
}

/// Targets for `matmul` of 1-D/2-D/batched operands (batch axes broadcast).
pub(crate) fn matmul_targets(operands: &[WideOperand]) -> Option<Vec<Target>> {
    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let geometry = MatmulGeometry::new(&shapes)?;
    let (left, right) = (&operands[0].values, &operands[1].values);

    if !geometry.fits(left.len(), right.len()) {
        return None;
    }

    let mut targets = Vec::new();
    for batch in 0..geometry.batch_count() {
        let (lo, ro) = geometry.offsets(batch);
        for row in 0..geometry.rows {
            for column in 0..geometry.columns {
                let left_terms: Vec<f64> = (0..geometry.depth)
                    .map(|k| left[lo + row * geometry.depth + k])
                    .collect();
                let right_terms: Vec<f64> = (0..geometry.depth)
                    .map(|k| right[ro + k * geometry.columns + column])
                    .collect();
                targets.push(dot_target(&left_terms, &right_terms));
            }
        }
    }

    Some(targets)
}

/// Target of one ascending-K FMA-chain dot product.
fn dot_target(left_terms: &[f64], right_terms: &[f64]) -> Target {
    let mut products = Vec::with_capacity(left_terms.len());

    for (&x, &y) in left_terms.iter().zip(right_terms) {
        products.push(x * y);
    }

    if left_terms
        .iter()
        .chain(right_terms)
        .any(|value| !value.is_finite())
    {
        // Class of a sum of products where any operand is non-finite: the hardware products
        // carry the infinite and NaN terms exactly.
        return match sum_class(&products) {
            Some(class) => Target::Class(class),
            None => Target::Class(NonFinite::Nan),
        };
    }

    if left_terms.is_empty() {
        return Target::Bits(0.0f64.to_bits());
    }

    let mut exact = DoubleDouble::zero();
    let mut abs_sum = DoubleDouble::zero();

    for (&x, &y) in left_terms.iter().zip(right_terms) {
        exact = exact.add_product(x, y);
        abs_sum = abs_sum.add_product(x.abs(), y.abs());
    }

    Target::Bounded {
        exact,
        abs_sum: abs_sum.value(),
        depth: train_station::contraction_depth(left_terms.len()),
        f32_depth: 0,
    }
}
