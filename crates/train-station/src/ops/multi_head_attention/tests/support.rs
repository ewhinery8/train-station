//! Operands for the tests and the definition of multi-head attention in scalar `f64`.

use super::super::{InProjection, MultiHeadAttention, Projection};
use crate::runtime::CpuExecutionOptions;
use crate::{BuiltinCpuProvider, F64_DTYPE, Runtime, Tensor};

/// `count` reproducible values in `[-0.5, 0.5)`.
pub(in super::super) fn values(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// A computed F32 or F64 tensor of `data`.
pub(in super::super) fn host(data: &[f64], shape: &[usize], double: bool) -> Tensor {
    let tensor = if double {
        Tensor::from_iter(data.iter().copied(), shape).unwrap()
    } else {
        Tensor::from_iter(data.iter().map(|&value| value as f32), shape).unwrap()
    };
    tensor.eval().unwrap();
    tensor
}

pub(in super::super) fn tensor(shape: &[usize], seed: u64, double: bool) -> Tensor {
    host(&values(shape.iter().product(), seed), shape, double)
}

/// Every element as `f64`, in logical order.
pub(in super::super) fn floats(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

/// Every element's bit pattern, in logical order.
pub(in super::super) fn bits(tensor: &Tensor) -> Vec<u64> {
    if tensor.dtype().identity() == F64_DTYPE.identity() {
        let elements = tensor.to_vec::<f64>().unwrap();
        elements.iter().map(|value| value.to_bits()).collect()
    } else {
        let elements = tensor.to_vec::<f32>().unwrap();
        elements
            .iter()
            .map(|value| u64::from(value.to_bits()))
            .collect()
    }
}

/// The row-major index of every element of `shape`.
pub(in super::super) fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    let count: usize = shape.iter().product();
    (0..count)
        .map(|mut flat| {
            let mut index = vec![0; shape.len()];
            for (slot, &extent) in index.iter_mut().zip(shape).rev() {
                *slot = flat % extent;
                flat /= extent;
            }
            index
        })
        .collect()
}

/// A Boolean tensor of `shape` holding `keep` of each index.
pub(in super::super) fn boolean(shape: &[usize], keep: impl Fn(&[usize]) -> bool) -> Tensor {
    let elements: Vec<bool> = indices(shape).iter().map(|index| keep(index)).collect();
    Tensor::from_bool_slice(&elements)
        .unwrap()
        .reshape(shape)
        .unwrap()
}

/// Asserts every element within `tolerance` of its want, relative above one.
pub(in super::super) fn assert_close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= tolerance * want.abs().max(1.0),
            "element {index}: {got} against {want}"
        );
    }
}

/// A runtime of `workers` workers.
pub(in super::super) fn runtime(workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// The leaves of one layer. Packed: the input weight and bias, then the output pair.
/// Separate: the query, key and value weights, each before its bias, then the output pair.
pub(in super::super) struct Weights {
    pub(in super::super) leaves: Vec<Tensor>,
    /// Query heads and key/value heads.
    pub(in super::super) heads: (usize, usize),
}

impl Weights {
    pub(in super::super) fn packed(width: usize, heads: usize, double: bool) -> Self {
        let shapes: [&[usize]; 4] = [&[3 * width, width], &[3 * width], &[width, width], &[width]];
        Self::seeded(&shapes, (heads, heads), double)
    }

    /// `widths` of the query, the keys and the values; query and key/value `heads`.
    pub(in super::super) fn separate(
        widths: [usize; 3],
        heads: (usize, usize),
        double: bool,
    ) -> Self {
        let [width, keys, values] = widths;
        let grouped = width / heads.0 * heads.1;
        let shapes: [&[usize]; 8] = [
            &[width, width],
            &[width],
            &[grouped, keys],
            &[grouped],
            &[grouped, values],
            &[grouped],
            &[width, width],
            &[width],
        ];
        Self::seeded(&shapes, heads, double)
    }

    fn seeded(shapes: &[&[usize]], heads: (usize, usize), double: bool) -> Self {
        let leaves = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                tensor(shape, 40 + index as u64, double)
                    .requires_grad(true)
                    .unwrap()
            })
            .collect();
        Self { leaves, heads }
    }

    pub(in super::super) fn layer(&self) -> MultiHeadAttention<'_> {
        let pair =
            |index: usize| Projection::new(&self.leaves[index], Some(&self.leaves[index + 1]));
        let layer = if self.leaves.len() == 4 {
            MultiHeadAttention::new(self.heads.0, InProjection::Packed(pair(0)), pair(2))
        } else {
            let input = InProjection::Separate {
                query: pair(0),
                key: pair(2),
                value: pair(4),
            };
            MultiHeadAttention::new(self.heads.0, input, pair(6))
        };
        layer.with_key_value_heads(self.heads.1)
    }

    /// The query, key, value and output projections as host weights and biases.
    fn projections(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let pair = |index: usize| (floats(&self.leaves[index]), floats(&self.leaves[index + 1]));
        if self.leaves.len() != 4 {
            return vec![pair(0), pair(2), pair(4), pair(6)];
        }

        let (weight, bias) = pair(0);
        let width = bias.len() / 3;
        let run = |part: usize| {
            let rows = part * width * width..(part + 1) * width * width;
            let outputs = part * width..(part + 1) * width;
            (weight[rows].to_vec(), bias[outputs].to_vec())
        };
        vec![run(0), run(1), run(2), pair(2)]
    }
}

/// Rows of `input` through a host weight and bias.
fn affine(input: &[f64], projection: &(Vec<f64>, Vec<f64>)) -> Vec<f64> {
    let (weight, bias) = projection;
    let width = weight.len() / bias.len();
    let mut projected = Vec::with_capacity(input.len() / width * bias.len());
    for row in input.chunks_exact(width) {
        for (weights, bias) in weight.chunks_exact(width).zip(bias) {
            let product: f64 = row
                .iter()
                .zip(weights)
                .map(|(left, right)| left * right)
                .sum();
            projected.push(product + bias);
        }
    }

    projected
}

/// The definition in `f64`: the output `[B, L, E]` of the layer of `weights` over the
/// query, key and value `operands`. `term` gives what the mask adds to the score of the
/// pair `[batch, head, row, key]`, or nothing when the pair is excluded.
pub(in super::super) fn definition(
    weights: &Weights,
    operands: [&Tensor; 3],
    term: &dyn Fn([usize; 4]) -> Option<f64>,
) -> Vec<f64> {
    let [query, key, value] = operands;
    let (batch, rows, keys) = (query.shape()[0], query.shape()[1], key.shape()[1]);
    let projections = weights.projections();
    let (heads, groups) = weights.heads;
    let width = projections[0].1.len();
    let depth = width / heads;
    let grouped = groups * depth;
    let queries = affine(&floats(query), &projections[0]);
    let keyed = affine(&floats(key), &projections[1]);
    let valued = affine(&floats(value), &projections[2]);
    let mut merged = vec![0.0; batch * rows * width];

    for index in indices(&[batch, heads, rows]) {
        let (sequence, head, row) = (index[0], index[1], index[2]);
        let group = head * groups / heads;
        let from = (sequence * rows + row) * width + head * depth;
        let at = |position: usize| (sequence * keys + position) * grouped + group * depth;
        let scores: Vec<Option<f64>> = (0..keys)
            .map(|position| {
                let lanes = queries[from..from + depth].iter();
                let dot: f64 = lanes
                    .zip(&keyed[at(position)..])
                    .map(|(left, right)| left * right)
                    .sum();
                term([sequence, head, row, position]).map(|term| dot / (depth as f64).sqrt() + term)
            })
            .collect();
        let peak = scores
            .iter()
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = scores
            .iter()
            .flatten()
            .map(|score| (score - peak).exp())
            .sum();
        for (position, score) in scores.iter().enumerate() {
            let Some(score) = score else { continue };
            let weight = (score - peak).exp() / total;
            for lane in 0..depth {
                merged[from + lane] += weight * valued[at(position) + lane];
            }
        }
    }

    affine(&merged, &projections[3])
}
