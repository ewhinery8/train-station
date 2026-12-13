//! Preregistered source-graph bounds for current-build finite primitive controls.
//! Every rounding hull includes both the exact-real local operation and its
//! published Float value. Induction through the primal/reverse graph therefore
//! encloses the mathematical function/VJP and the declared source evaluation.
//! These bounds are independent of the fused operation's internal statistics.
use crate::correctness::oracle::score::ScoredCase;
use crate::correctness::oracle::training_bounds::Bounds;
use crate::correctness::oracle::training_interval::{Interval, sum_f32};

pub(super) fn evaluate(case: ScoredCase<'_>, seed: Option<&[f32]>) -> Option<Bounds> {
    match case.0 {
        "layer_norm_primitives" | "rms_norm_primitives" => {
            super::training_primitive_norm::evaluate(case, seed)
        }
        "cross_entropy_primitives" => super::training_primitive_entropy::evaluate(case, seed),
        "scaled_dot_product_attention_primitives" => {
            super::training_primitive_attention::evaluate(case, seed)
        }
        _ => None,
    }
}

pub(super) fn mean(values: &[Interval]) -> Interval {
    sum_f32(values)
        .div(Interval::point(values.len() as f64))
        .f32()
}

pub(super) fn mean_adjoint(cotangent: Interval, count: usize) -> Interval {
    let coefficient = Interval::point(1.0)
        .div(Interval::point(count as f64))
        .f32();
    cotangent.mul(coefficient).f32()
}

/// Ascending-K Float FMA; the exact product/add is retained until one Float hull.
pub(super) fn dot(terms: impl Iterator<Item = (Interval, Interval)>) -> Interval {
    terms.fold(Interval::point(0.0), |sum, (left, right)| {
        left.mul(right).add(sum).f32()
    })
}
