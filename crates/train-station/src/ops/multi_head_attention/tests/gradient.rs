//! Gradients of every operand and weight: central differences in F64, and the layer
//! written out with other operations in F32.

use super::super::{InProjection, MultiHeadAttention, Projection};
use crate::ops::multi_head_attention::tests::support::{
    Weights, assert_close, boolean, floats, host, tensor, values,
};
use crate::{AttentionOptions, Tensor, no_grad};

const STEP: f64 = 1e-6;

type Host = (Vec<f64>, Vec<usize>);

fn seeded(shapes: &[&[usize]]) -> Vec<Host> {
    let host = |(index, shape): (usize, &&[usize])| {
        let count = shape.iter().product();
        (values(count, 60 + index as u64), shape.to_vec())
    };
    shapes.iter().enumerate().map(host).collect()
}

/// Checks the recorded gradient of a weighted sum of `build`'s output in every element of
/// every operand against central differences.
fn differences(operands: &[Host], build: &dyn Fn(&[Tensor]) -> Tensor) {
    let tensors = |operands: &[Host], tracked: bool| -> Vec<Tensor> {
        let leaf = |(data, shape): &Host| {
            let leaf = host(data, shape, true);
            if tracked {
                leaf.requires_grad(true).unwrap()
            } else {
                leaf
            }
        };
        operands.iter().map(leaf).collect()
    };

    let tracked = tensors(operands, true);
    let output = build(&tracked);
    let weights = values(floats(&output).len(), 77);
    let weighted = output.mul(&host(&weights, output.shape(), true)).unwrap();
    weighted.sum().unwrap().backward().unwrap();
    let loss = |operands: &[Host]| -> f64 {
        let _guard = no_grad();
        let output = floats(&build(&tensors(operands, false)));
        output
            .iter()
            .zip(&weights)
            .map(|(left, right)| left * right)
            .sum()
    };

    for (index, (data, _)) in operands.iter().enumerate() {
        let recorded = floats(&tracked[index].grad().expect("every operand has a gradient"));
        assert_eq!(recorded.len(), data.len());
        for (element, recorded) in recorded.iter().enumerate() {
            let shifted = |step: f64| {
                let mut moved = operands.to_vec();
                moved[index].0[element] += step;
                loss(&moved)
            };
            let numeric = (shifted(STEP) - shifted(-STEP)) / (2.0 * STEP);
            assert!(
                (recorded - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "operand {index} element {element}: {recorded} against {numeric}"
            );
        }
    }
}

#[test]
fn packed_gradients_match_central_differences() {
    let keys = boolean(&[2, 4], |index| index[0] == 0 || index[1] != 2);
    // The packed weights, the query, the keys, the values and a float mask.
    let cross = seeded(&[
        &[12, 4],
        &[12],
        &[4, 4],
        &[4],
        &[2, 3, 4],
        &[2, 4, 4],
        &[2, 4, 4],
        &[3, 4],
    ]);
    differences(&cross, &|leaves| {
        let input = InProjection::Packed(Projection::new(&leaves[0], Some(&leaves[1])));
        let output = Projection::new(&leaves[2], Some(&leaves[3]));
        MultiHeadAttention::new(2, input, output)
            .with_mask(Some(&leaves[7]))
            .with_key_mask(Some(&keys))
            .with_causal(true)
            .forward(&leaves[4], (&leaves[5], &leaves[6]))
            .unwrap()
    });

    // One operand for the query, the keys and the values, batched and unbatched.
    for shape in [&[2, 3, 4][..], &[3, 4]] {
        let shared = seeded(&[&[12, 4], &[12], &[4, 4], &[4], shape]);
        differences(&shared, &|leaves| {
            let input = InProjection::Packed(Projection::new(&leaves[0], Some(&leaves[1])));
            let output = Projection::new(&leaves[2], Some(&leaves[3]));
            MultiHeadAttention::new(2, input, output)
                .with_causal(true)
                .self_attention(&leaves[4])
                .unwrap()
        });
    }
}

#[test]
fn separate_and_grouped_gradients_match_central_differences() {
    let mask = boolean(&[3, 4], |index| {
        index[1] == 0 || (index[0] + index[1]) % 3 != 0
    });
    for groups in [4, 2, 1] {
        // Query, key and value weights with their biases, the output pair, the operands.
        let operands = seeded(&[
            &[4, 4],
            &[4],
            &[groups, 3],
            &[groups],
            &[groups, 5],
            &[groups],
            &[4, 4],
            &[4],
            &[2, 3, 4],
            &[2, 4, 3],
            &[2, 4, 5],
        ]);
        differences(&operands, &|leaves| {
            let pair = |index: usize| Projection::new(&leaves[index], Some(&leaves[index + 1]));
            let input = InProjection::Separate {
                query: pair(0),
                key: pair(2),
                value: pair(4),
            };
            MultiHeadAttention::new(4, input, pair(6))
                .with_key_value_heads(groups)
                .with_mask(Some(&mask))
                .forward(&leaves[8], (&leaves[9], &leaves[10]))
                .unwrap()
        });
    }
}

/// The packed layer written out: `linear` projections, copied heads, one materialized
/// Boolean mask and no flag.
fn composed(weights: &Weights, operands: (&Tensor, &Tensor), mask: &Tensor) -> Tensor {
    let (input, memory) = operands;
    let split = |tensor: &Tensor, part: i64| {
        let weight = weights.leaves[0].narrow(0, part * 8, 8).unwrap();
        let bias = weights.leaves[1].narrow(0, part * 8, 8).unwrap();
        let projected = tensor.linear(&weight, Some(&bias)).unwrap();
        let heads = [tensor.shape()[0], tensor.shape()[1], 2, 4];
        let heads = projected.reshape(&heads).unwrap().transpose(1, 2).unwrap();
        heads.contiguous().unwrap()
    };
    let heads = split(input, 0)
        .scaled_dot_product_attention_with(
            &split(memory, 1),
            &split(memory, 2),
            Some(mask),
            AttentionOptions::new(),
        )
        .unwrap();
    let merged = heads.transpose(1, 2).unwrap().contiguous().unwrap();
    merged
        .reshape(&[input.shape()[0], input.shape()[1], 8])
        .unwrap()
        .linear(&weights.leaves[2], Some(&weights.leaves[3]))
        .unwrap()
}

#[test]
fn single_precision_gradients_match_the_explicit_composition() {
    let weights = Weights::packed(8, 2, false);
    let leaf = |shape: &[usize], seed| tensor(shape, seed, false).requires_grad(true).unwrap();
    let (input, memory) = (leaf(&[3, 5, 8], 1), leaf(&[3, 5, 8], 2));
    let real = |batch: usize, key: usize| batch != 1 || key < 3;
    let keys = boolean(&[3, 5], |index| real(index[0], index[1]));
    let mask = boolean(&[3, 2, 5, 5], |index| {
        real(index[0], index[3]) && index[3] <= index[2]
    });
    let leaves: Vec<&Tensor> = weights.leaves.iter().chain([&input, &memory]).collect();
    let gradients = |output: &Tensor| -> Vec<Vec<f64>> {
        for leaf in &leaves {
            leaf.zero_grad().unwrap();
        }
        output.square().unwrap().sum().unwrap().backward().unwrap();
        let read = |leaf: &&Tensor| floats(&leaf.grad().expect("every leaf has a gradient"));
        leaves.iter().map(read).collect()
    };

    let layer = weights.layer().with_key_mask(Some(&keys)).with_causal(true);
    let entry = layer.cross_attention(&input, &memory).unwrap();
    let written = composed(&weights, (&input, &memory), &mask);
    assert_close(&floats(&entry), &floats(&written), 1e-5);
    let (got, want) = (gradients(&entry), gradients(&written));
    for (got, want) in got.iter().zip(&want) {
        assert_close(got, want, 2e-4);
    }
}
