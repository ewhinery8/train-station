//! Independent F64 reductions. Does not call the candidate kernels.

use train_station::canonical_sum_depth;

use crate::correctness::oracle::ddouble::sum_dd;
use crate::correctness::oracle::eval::{OracleValues, first};
use crate::correctness::oracle::types::SignedZeroRule;

pub(super) fn exact_reduction(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> OracleValues {
    let shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let values = first(inputs);
    let plan = plan_of(shape, attributes);
    let mut bytes = Vec::new();
    let mut scored = Vec::new();

    if plan.output_count == 0 {
        return exact_bytes(bytes, scored);
    }

    for row in 0..plan.output_count {
        let lane = gather(values, shape, &plan, row);
        match family {
            "argmin" | "argmax" if !lane.is_empty() => {
                let index = extreme_index(family == "argmin", &lane) as i64;
                bytes.extend_from_slice(&index.to_le_bytes());
                scored.push(index as f64);
            }
            "any" => {
                let bit = lane.iter().any(|value| *value != 0.0);
                bytes.push(u8::from(bit));
                scored.push(if bit { 1.0 } else { 0.0 });
            }
            "all" => {
                let bit = lane.iter().all(|value| *value != 0.0);
                bytes.push(u8::from(bit));
                scored.push(if bit { 1.0 } else { 0.0 });
            }
            _ => {}
        }
    }

    exact_bytes(bytes, scored)
}

fn exact_bytes(bytes: Vec<u8>, values: Vec<f64>) -> OracleValues {
    OracleValues {
        values,
        abs_sums: Vec::new(),
        depths: Vec::new(),
        uncertainty: Vec::new(),
        exactness: "index_or_bool_exact",
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: Some(bytes),
    }
}

pub(super) fn reduce_values(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> OracleValues {
    let shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let values = first(inputs);
    let plan = plan_of(shape, attributes);
    let mut out = Vec::with_capacity(plan.output_count.max(1));
    let mut abs_sums = Vec::with_capacity(plan.output_count.max(1));
    let mut uncertainty = Vec::with_capacity(plan.output_count.max(1));
    let mut depths = Vec::with_capacity(plan.output_count.max(1));

    if plan.output_count == 0 {
        return OracleValues {
            values: out,
            abs_sums,
            depths,
            uncertainty,
            exactness: "reduction_row",
            signed_zeros: SignedZeroRule::Exact,
            bool_bytes: None,
        };
    }

    for row in 0..plan.output_count {
        let lane = gather(values, shape, &plan, row);
        let (value, abs_sum, depth, uncertain) = reduce_lane(family, &lane);
        out.push(value);
        abs_sums.push(abs_sum);
        depths.push(depth);
        uncertainty.push(uncertain);
    }

    OracleValues {
        values: out,
        abs_sums,
        depths,
        uncertainty,
        exactness: "reduction_row",
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: None,
    }
}

pub(super) fn reduce_vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Vec<Vec<f64>> {
    let shape = shapes.first().map(Vec::as_slice).unwrap_or(&[]);
    let values = first(inputs);
    let plan = plan_of(shape, attributes);
    let mut grad = vec![0.0; values.len()];

    if plan.output_count == 0 || plan.reduced_extent == 0 {
        return vec![grad];
    }

    for row in 0..plan.output_count {
        let scale = seed.get(row).copied().unwrap_or(0.0);
        let lane = gather(values, shape, &plan, row);
        match family {
            "sum_dims" => {
                for step in 0..lane.len() {
                    let index = place(shape, &plan, row, step);
                    grad[index] += scale;
                }
            }
            "mean" => {
                let factor = scale / plan.reduced_extent as f64;
                for step in 0..lane.len() {
                    let index = place(shape, &plan, row, step);
                    grad[index] += factor;
                }
            }
            "product" => product_grad(&mut grad, shape, &plan, row, &lane, scale),
            "min" | "max" => {
                let winner = extreme_index(family == "min", &lane);
                let selected = lane[winner];
                let ties = lane.iter().filter(|&&value| value == selected).count();
                // Pinned amin/amax divide before multiplying by the equality mask. A NaN
                // selection has no equal lanes: even a finite seed yields NaN in every slot.
                let share = scale / ties as f64;
                for (step, &value) in lane.iter().enumerate() {
                    grad[place(shape, &plan, row, step)] =
                        share * if value == selected { 1.0 } else { 0.0 };
                }
            }
            _ => {}
        }
    }

    vec![grad]
}

fn product_grad(
    grad: &mut [f64],
    shape: &[usize],
    plan: &Plan,
    row: usize,
    lane: &[f64],
    scale: f64,
) {
    let mut zeros = 0usize;
    let mut first_zero = 0usize;

    for (step, value) in lane.iter().enumerate() {
        if *value == 0.0 {
            if zeros == 0 {
                first_zero = step;
            }
            zeros += 1;
        }
    }

    if zeros >= 2 {
        return;
    }

    if zeros == 0 {
        let mut product = 1.0;
        for value in lane {
            product *= *value;
        }
        for (step, value) in lane.iter().enumerate() {
            grad[place(shape, plan, row, step)] += scale * (product / *value);
        }
        return;
    }

    let mut others = 1.0;

    for (step, value) in lane.iter().enumerate() {
        if step != first_zero {
            others *= *value;
        }
    }

    grad[place(shape, plan, row, first_zero)] += scale * others;
}

fn reduce_lane(family: &str, lane: &[f64]) -> (f64, f64, u64, f64) {
    if lane.is_empty() {
        let value = match family {
            "product" => 1.0,
            "mean" => f64::NAN,
            "min" | "max" => f64::NAN,
            _ => 0.0,
        };
        return (value, 0.0, 0, 0.0);
    }

    match family {
        "product" => {
            let mut product = 1.0;
            for value in lane {
                product *= *value;
            }

            let depth = (lane.len() as u64).saturating_sub(1);
            let abs = product.abs().max(1.0);
            let uncertain = abs * (lane.len() as f64) * f64::EPSILON;

            if certified_product_overflow(lane, product, uncertain, depth) {
                return (f64::INFINITY.copysign(product), 1.0, depth, 0.0);
            }

            (product, abs, depth, uncertain)
        }
        "min" => (lane[extreme_index(true, lane)], 1.0, 0, 0.0),
        "max" => (lane[extreme_index(false, lane)], 1.0, 0, 0.0),
        _ if lane.iter().any(|value| !value.is_finite()) => {
            // A nonfinite lane has an exactly determined IEEE sum (NaN, one signed infinity, or
            // NaN for opposite infinities); the double-double error terms would be NaN.
            let total: f64 = lane.iter().sum();
            let depth = canonical_sum_depth(lane.len());

            if family == "mean" {
                (total / lane.len() as f64, 1.0, depth, 0.0)
            } else {
                (total, 1.0, depth, 0.0)
            }
        }
        _ => {
            let acc = sum_dd(lane);
            let abs: f64 = lane.iter().map(|value| value.abs()).sum();
            let depth = canonical_sum_depth(lane.len());
            let uncertain = acc.lo().abs() + (lane.len() as f64) * f64::EPSILON * abs.max(1.0);

            if family == "mean" {
                let n = lane.len() as f64;
                (acc.value() / n, abs / n, depth, uncertain / n)
            } else {
                (acc.value(), abs, depth, uncertain)
            }
        }
    }
}

/// With finite magnitudes >= 1, overflow is absorbing: no later zero, underflow or NaN
/// can change its class. The lower error bound must exceed the F32 overflow midpoint.
#[allow(clippy::too_many_arguments)]
fn certified_product_overflow(lane: &[f64], product: f64, uncertainty: f64, depth: u64) -> bool {
    if !product.is_finite()
        || !lane
            .iter()
            .all(|value| value.is_finite() && value.abs() >= 1.0)
    {
        return false;
    }

    let Some(gamma) = super::bound::gamma_d(depth) else {
        return false;
    };

    let overflow_midpoint = f64::from(f32::MAX) + 2.0f64.powi(103);

    (product.abs() - uncertainty) * (1.0 - gamma) > overflow_midpoint
}

fn extreme_index(minimum: bool, lane: &[f64]) -> usize {
    let mut best = 0usize;

    for (index, value) in lane.iter().enumerate().skip(1) {
        let current = lane[best];
        if current.is_nan() {
            continue;
        }
        if value.is_nan() || (minimum && *value < current) || (!minimum && *value > current) {
            best = index;
        }
    }

    best
}

pub(super) struct Plan {
    reduced: Vec<usize>,
    kept: Vec<usize>,
    pub(super) reduced_extent: usize,
    pub(super) output_count: usize,
}

pub(super) fn plan_of(shape: &[usize], attributes: &[u8]) -> Plan {
    let (keepdim, dims) = decode(attributes);

    let reduced = if shape.is_empty() {
        Vec::new()
    } else if dims.is_empty() {
        (0..shape.len()).collect()
    } else {
        let mut axes: Vec<usize> = dims.iter().map(|dim| wrap(*dim, shape.len())).collect();
        axes.sort_unstable();
        axes.dedup();
        axes
    };
    let kept: Vec<usize> = (0..shape.len())
        .filter(|axis| !reduced.contains(axis))
        .collect();

    let reduced_extent = if shape.is_empty() {
        1
    } else {
        reduced.iter().map(|axis| shape[*axis]).product()
    };

    let output_count = if keepdim {
        shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| if reduced.contains(&axis) { 1 } else { *dim })
            .product()
    } else if kept.is_empty() {
        1
    } else {
        kept.iter().map(|axis| shape[*axis]).product()
    };

    Plan {
        reduced,
        kept,
        reduced_extent,
        output_count,
    }
}

fn decode(attributes: &[u8]) -> (bool, Vec<isize>) {
    if attributes.len() < 5 {
        return (false, Vec::new());
    }
    let keepdim = attributes[0] != 0;
    let count =
        u32::from_le_bytes([attributes[1], attributes[2], attributes[3], attributes[4]]) as usize;

    let mut dims = Vec::with_capacity(count);
    let (chunks, _) = attributes[5..].as_chunks::<8>();
    for chunk in chunks.iter().take(count) {
        dims.push(i64::from_le_bytes(*chunk) as isize);
    }

    (keepdim, dims)
}

fn wrap(dim: isize, rank: usize) -> usize {
    let extent = rank.max(1) as isize;
    let axis = if dim < 0 { dim + extent } else { dim };
    axis.max(0) as usize
}

pub(super) fn gather(values: &[f64], shape: &[usize], plan: &Plan, row: usize) -> Vec<f64> {
    if plan.reduced_extent == 0 {
        return Vec::new();
    }
    (0..plan.reduced_extent)
        .map(|step| {
            values
                .get(place(shape, plan, row, step))
                .copied()
                .unwrap_or(0.0)
        })
        .collect()
}

pub(super) fn place(shape: &[usize], plan: &Plan, row: usize, step: usize) -> usize {
    let mut coords = vec![0usize; shape.len()];
    decode_index(step, &plan.reduced, shape, &mut coords);
    decode_index(row, &plan.kept, shape, &mut coords);

    let mut linear = 0usize;
    for (axis, dim) in shape.iter().copied().enumerate() {
        linear = linear.saturating_mul(dim).saturating_add(coords[axis]);
    }

    linear
}

fn decode_index(index: usize, axes: &[usize], shape: &[usize], coords: &mut [usize]) {
    let mut rest = index;

    for &axis in axes.iter().rev() {
        let dim = shape[axis];
        coords[axis] = if dim == 0 { 0 } else { rest % dim };
        rest /= dim.max(1);
    }
}
