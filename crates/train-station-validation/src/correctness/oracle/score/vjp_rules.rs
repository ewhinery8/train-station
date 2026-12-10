//! VJP reduction depths, zero rules and slot metrics.
use super::{ELEMENTWISE_VJP_MAX_ULP, SignedZeroRule, SlotMetric, score_bound_ratios, score_ulp};
use crate::correctness::oracle::eval_broadcast::MatmulGeometry;
fn vjp_bound_depth(family: &str, shapes: &[Vec<usize>], slot: usize, len: usize) -> u64 {
    match family {
        "sum" => 0,
        "linear" => linear_vjp_depth(shapes, slot),
        "matmul" | "bmm" => {
            let Some(geometry) = MatmulGeometry::new(shapes) else {
                return super::bound::sequential_depth(len.max(1));
            };

            // dA reduces N per batch; dB reduces M per batch; broadcast batches add more terms.
            let per_batch = if slot == 0 {
                geometry.columns
            } else {
                geometry.rows
            };
            let reduced = per_batch * geometry.batch_repeats(slot);
            train_station::contraction_depth(reduced.max(1))
        }
        _ => super::bound::sequential_depth(len.max(1)),
    }
}

fn linear_vjp_depth(shapes: &[Vec<usize>], slot: usize) -> u64 {
    let input = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let weight = shapes.get(1).map(Vec::as_slice).unwrap_or(&[]);

    let outputs = if weight.len() <= 1 {
        1
    } else {
        weight.first().copied().unwrap_or(0)
    };
    let prefix = input[..input.len().saturating_sub(1)]
        .iter()
        .product::<usize>();

    let reduced = if slot == 0 { outputs } else { prefix };
    train_station::contraction_depth(reduced.max(1))
}

/// Signed zeros in a gradient slot. The index family routes cotangent samples
/// without arithmetic, so `-0` must arrive as `-0` (ATen `slice_backward` keeps it).
fn vjp_zero_rule(family: &str, slot: usize) -> SignedZeroRule {
    match (family, slot) {
        ("index", _)
        | ("set_index", 0)
        | ("gather" | "index_select" | "masked_select" | "masked_fill", 0)
        | ("scatter" | "scatter_add" | "masked_scatter", 0 | 2) => SignedZeroRule::Exact,
        _ => SignedZeroRule::Ignore,
    }
}

/// Score one finite, equal-length gradient buffer. Callers reject length and non-finite slots.
pub(crate) fn score_slot_metric(
    context: (&str, &[Vec<usize>], usize, bool),
    index: usize,
    buffers: (&[f32], &[f64]),
) -> SlotMetric {
    let (family, shapes, seed_len, bound_ratio) = context;
    let (candidate, oracle) = buffers;

    // A scatter's source gradient may be shorter than the cotangent without being a
    // reduction: every lane is a copy of one cotangent lane, or zero.
    let copies = matches!(family, "scatter" | "scatter_add" | "masked_scatter");
    if bound_ratio || (oracle.len() < seed_len && !copies) {
        // Broadcast-reduced VJP slots are reductions; score by bound ratio.
        let abs_sums: Vec<f64> = oracle.iter().map(|value| value.abs().max(1.0)).collect();
        let depth = vjp_bound_depth(family, shapes, index, oracle.len())
            .max(seed_len.saturating_div(oracle.len().max(1)) as u64);
        let depths = vec![depth.max(1); oracle.len()];
        let uncertainty = vec![0.0; oracle.len()];
        let (status, ratio) =
            score_bound_ratios(candidate, oracle, &uncertainty, &abs_sums, &depths);

        return SlotMetric {
            status,
            max_ulp: 0,
            histogram: super::ulp::UlpHistogram::empty(),
            bound_max: ratio,
            used_bound: true,
        };
    }

    let (status, max_ulp, histogram) = score_ulp(
        candidate,
        oracle,
        vjp_zero_rule(family, index),
        ELEMENTWISE_VJP_MAX_ULP,
    );

    SlotMetric {
        status,
        max_ulp,
        histogram,
        bound_max: 0.0,
        used_bound: false,
    }
}
