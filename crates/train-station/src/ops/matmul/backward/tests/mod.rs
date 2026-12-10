//! Gradients of a matmul operand that carries none of the cotangent's batch: the right one
//! is one contraction over every batch element; the left one stays a product per element
//! reduced by the sum tree.

use crate::dtype::{C64, C128, Complex};
use crate::{
    BF16_DTYPE, BackwardOptions, Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, GradientOptions,
    ReduceOptions, Tensor,
};

/// `[left] @ [right]` shapes: right folded, left folded, unit middle, rank 4, vectors,
/// empty batch, empty rows, empty contraction and one batch element (not folded).
const CASES: [(&[usize], &[usize]); 13] = [
    (&[3, 5, 7], &[7, 6]),
    (&[5, 7], &[3, 7, 6]),
    (&[4, 1, 7], &[7, 6]),
    (&[5, 7], &[4, 7, 1]),
    (&[2, 3, 5, 7], &[7, 6]),
    (&[5, 7], &[2, 3, 7, 6]),
    (&[3, 5, 7], &[7]),
    (&[7], &[3, 7, 6]),
    (&[0, 5, 7], &[7, 6]),
    (&[3, 0, 7], &[7, 6]),
    (&[3, 5, 0], &[0, 6]),
    (&[1, 5, 7], &[7, 6]),
    (&[9, 33, 70], &[70, 65]),
];

fn values(count: usize, salt: u32) -> Vec<f64> {
    let mut state = 0x9e37_79b9u32 ^ salt.wrapping_mul(0x85eb_ca6b);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state as i32) / f64::from(1u32 << 29) / 3.0
        })
        .collect()
}

fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    let wide = tensor.cast(&F64_DTYPE).unwrap();
    let values = wide.to_vec::<f64>().unwrap();
    values.into_iter().map(f64::to_bits).collect()
}

/// `[.., M, K]` as `[batch * M, K]`.
fn packed(tensor: &Tensor) -> Tensor {
    let rank = tensor.rank();
    let width = tensor.shape()[rank - 1];
    let rows = tensor.shape()[..rank - 1].iter().product();
    tensor
        .contiguous()
        .unwrap()
        .reshape(&[rows, width])
        .unwrap()
}

struct Observed {
    left: Tensor,
    right: Tensor,
    seed: Tensor,
    left_gradient: Tensor,
    right_gradient: Tensor,
}

fn observe(shapes: (&[usize], &[usize]), dtype: &Dtype) -> Observed {
    let (left_shape, right_shape) = shapes;
    let count = |shape: &[usize]| shape.iter().product::<usize>();
    let left = tensor(&values(count(left_shape), 1), left_shape, dtype);
    let right = tensor(&values(count(right_shape), 2), right_shape, dtype);
    let left_leaf = left.clone().requires_grad(true).unwrap();
    let right_leaf = right.clone().requires_grad(true).unwrap();
    let output = left_leaf.matmul(&right_leaf).unwrap();
    let seed = tensor(&values(output.numel(), 3), output.shape(), dtype);
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    Observed {
        left,
        right,
        seed,
        left_gradient: left_leaf.grad().unwrap(),
        right_gradient: right_leaf.grad().unwrap(),
    }
}

/// The cotangent and the other operand as rank-3 matrices, rank-1 axes restored.
fn matrices(observed: &Observed) -> (Tensor, Tensor, Tensor) {
    let left = if observed.left.rank() == 1 {
        observed.left.unsqueeze(0).unwrap()
    } else {
        observed.left.clone()
    };
    let right = if observed.right.rank() == 1 {
        observed.right.unsqueeze(-1).unwrap()
    } else {
        observed.right.clone()
    };
    let mut seed = observed.seed.clone();
    if observed.left.rank() == 1 {
        seed = seed.unsqueeze(-2).unwrap();
    }
    if observed.right.rank() == 1 {
        seed = seed.unsqueeze(-1).unwrap();
    }
    (left, right, seed)
}

/// Which operand is shared: the one of rank at most 2 when the other carries a batch of
/// more than one element. Only a shared right operand folds.
fn folded(shapes: (&[usize], &[usize])) -> (bool, bool) {
    let batch = |shape: &[usize]| {
        shape[..shape.len().saturating_sub(2)]
            .iter()
            .product::<usize>()
    };
    let (left, right) = shapes;
    (
        left.len() <= 2 && right.len() > 2 && batch(right) > 1,
        right.len() <= 2 && left.len() > 2 && batch(left) > 1,
    )
}

#[test]
fn shared_right_folds_and_shared_left_reduces_per_element() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for shapes in CASES {
            let observed = observe(shapes, dtype);
            let (left, right, seed) = matrices(&observed);
            let (shared_left, fold_right) = folded(shapes);
            let half = dtype == &F16_DTYPE || dtype == &BF16_DTYPE;
            let wide = |tensor: &Tensor| {
                if half {
                    tensor.cast(&F32_DTYPE).unwrap()
                } else {
                    tensor.clone()
                }
            };

            if fold_right {
                let product = wide(&packed(&left))
                    .transpose(0, 1)
                    .unwrap()
                    .matmul(&wide(&packed(&seed)))
                    .unwrap()
                    .cast(dtype)
                    .unwrap();
                let expected = product.reshape(observed.right.shape()).unwrap();
                assert_eq!(
                    bits(&observed.right_gradient),
                    bits(&expected),
                    "{dtype:?} {shapes:?}"
                );
            }
            if shared_left {
                // The product per batch element, then the tree over the batch axes.
                let products = wide(&seed)
                    .matmul(&wide(&right).transpose(-1, -2).unwrap())
                    .unwrap();
                let batch: Vec<isize> = (0..products.rank() as isize - 2).collect();
                let reduced = products
                    .sum_dims(&ReduceOptions::new(batch, false))
                    .unwrap()
                    .cast(dtype)
                    .unwrap();
                let expected = reduced.reshape(observed.left.shape()).unwrap();
                assert_eq!(
                    bits(&observed.left_gradient),
                    bits(&expected),
                    "{dtype:?} {shapes:?}"
                );
            }
        }
    }
}

/// The folded right gradient with more than one output column is the ascending fused
/// chain over `(batch, row)`, written from the definition.
#[test]
fn folded_gradients_follow_the_ascending_chain() {
    for shapes in [CASES[0], CASES[4], CASES[12]] {
        let observed = observe(shapes, &F32_DTYPE);
        let (left, _, seed) = matrices(&observed);
        let left = packed(&left).to_vec::<f32>().unwrap();
        let seed = packed(&seed).to_vec::<f32>().unwrap();
        let (width, columns) = (shapes.1[0], shapes.1[1]);
        let rows = left.len() / width;
        let mut expected = Vec::with_capacity(width * columns);
        for k in 0..width {
            for column in 0..columns {
                let mut sum = 0.0f32;
                for row in 0..rows {
                    sum = left[row * width + k].mul_add(seed[row * columns + column], sum);
                }
                expected.push(f64::from(sum).to_bits());
            }
        }
        assert_eq!(bits(&observed.right_gradient), expected, "{shapes:?}");
    }
}

fn dyadic<C: Complex>(count: usize, salt: usize) -> Vec<C> {
    (0..count)
        .map(|index| {
            C::from_parts(
                ((index + salt) % 7) as f64 * 0.125 - 0.375,
                ((index * 3 + salt) % 5) as f64 * 0.125 - 0.25,
            )
        })
        .collect()
}

/// `sum over terms of left * conj(right)` or `conj(left) * right`, exact for dyadic parts.
fn multiply_add(sum: (f64, f64), left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        sum.0 + left.0 * right.0 - left.1 * right.1,
        sum.1 + left.0 * right.1 + left.1 * right.0,
    )
}

fn complex_case<C: Complex>() {
    // `[3, 5, 4] @ [4, 6]`: dB = Σ conj(A) G. `[5, 4] @ [3, 4, 6]`: dA = Σ G conj(B).
    let (batch, rows, width, columns) = (3, 5, 4, 6);
    let lefts = dyadic::<C>(batch * rows * width, 1);
    let rights = dyadic::<C>(width * columns, 2);
    let cotangents = dyadic::<C>(batch * rows * columns, 3);
    let left = Tensor::from_iter(lefts.iter().copied(), &[batch, rows, width]).unwrap();
    let right = Tensor::from_iter(rights.iter().copied(), &[width, columns]).unwrap();
    let right = right.requires_grad(true).unwrap();
    let seed = Tensor::from_iter(cotangents.iter().copied(), &[batch, rows, columns]).unwrap();
    let output = left.matmul(&right).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
    let actual = right.grad().unwrap().to_vec::<C>().unwrap();
    for k in 0..width {
        for column in 0..columns {
            let mut sum = (0.0, 0.0);
            for row in 0..batch * rows {
                let (real, imaginary) = lefts[row * width + k].parts();
                sum = multiply_add(
                    sum,
                    (real, -imaginary),
                    cotangents[row * columns + column].parts(),
                );
            }
            assert_eq!(actual[k * columns + column].parts(), sum, "dB {k} {column}");
        }
    }

    let lefts = dyadic::<C>(rows * width, 4);
    let rights = dyadic::<C>(batch * width * columns, 5);
    let left = Tensor::from_iter(lefts.iter().copied(), &[rows, width]).unwrap();
    let left = left.requires_grad(true).unwrap();
    let right = Tensor::from_iter(rights.iter().copied(), &[batch, width, columns]).unwrap();
    let seed = Tensor::from_iter(cotangents.iter().copied(), &[batch, rows, columns]).unwrap();
    let output = left.matmul(&right).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
    let actual = left.grad().unwrap().to_vec::<C>().unwrap();
    for row in 0..rows {
        for k in 0..width {
            let mut sum = (0.0, 0.0);
            for element in 0..batch {
                for column in 0..columns {
                    let (real, imaginary) =
                        rights[(element * width + k) * columns + column].parts();
                    let cotangent = cotangents[(element * rows + row) * columns + column].parts();
                    sum = multiply_add(sum, cotangent, (real, -imaginary));
                }
            }
            assert_eq!(actual[row * width + k].parts(), sum, "dA {row} {k}");
        }
    }
}

#[test]
fn folded_complex_gradients_conjugate_the_other_operand() {
    complex_case::<C64>();
    complex_case::<C128>();
}

fn gradient(output: &Tensor, input: &Tensor, graph: bool) -> Tensor {
    let options = GradientOptions {
        create_graph: graph,
        ..Default::default()
    };
    let mut gradients = Tensor::gradients(&[output], &[input], options).unwrap();
    gradients.remove(0).unwrap()
}

/// Second derivatives through a shared operand's gradient: `z = Σ (x w)²` with that
/// gradient differentiated again with respect to the batched one, for a shared right (folded)
/// and a shared left operand. Integer values: exact.
#[test]
fn folded_gradients_carry_second_derivatives() {
    let x = Tensor::from_iter((0..12).map(|index| (index % 5) as f32 - 2.0), &[2, 2, 3]).unwrap();
    let w = Tensor::from_iter([1.0f32, -2., 3., 0., -1., 2.], &[3, 2]).unwrap();
    let (x, w) = (
        x.requires_grad(true).unwrap(),
        w.requires_grad(true).unwrap(),
    );
    let z = x.matmul(&w).unwrap().square().unwrap().sum().unwrap();
    let first = gradient(&z, &w, true);
    let second = gradient(&first.sum().unwrap(), &x, false);
    let (xs, ws) = (x.to_vec::<f32>().unwrap(), w.to_vec::<f32>().unwrap());
    let y = |row: usize, column: usize| {
        (0..3)
            .map(|k| xs[row * 3 + k] * ws[k * 2 + column])
            .sum::<f32>()
    };
    let expected: Vec<f32> = (0..12)
        .map(|index| {
            let (row, j) = (index / 3, index % 3);
            let outputs = y(row, 0) + y(row, 1);
            let inputs: f32 = (0..3).map(|k| xs[row * 3 + k]).sum();
            2.0 * (outputs + inputs * (ws[j * 2] + ws[j * 2 + 1]))
        })
        .collect();
    assert_eq!(second.to_vec::<f32>().unwrap(), expected);

    let x = Tensor::from_iter((0..6).map(|index| (index % 4) as f32 - 1.0), &[2, 3]).unwrap();
    let w = Tensor::from_iter((0..12).map(|index| (index % 5) as f32 - 2.0), &[2, 3, 2]).unwrap();
    let (x, w) = (
        x.requires_grad(true).unwrap(),
        w.requires_grad(true).unwrap(),
    );
    let z = x.matmul(&w).unwrap().square().unwrap().sum().unwrap();
    let first = gradient(&z, &x, true);
    let second = gradient(&first.sum().unwrap(), &w, false);
    let (xs, ws) = (x.to_vec::<f32>().unwrap(), w.to_vec::<f32>().unwrap());
    let y = |batch: usize, row: usize, column: usize| {
        (0..3)
            .map(|k| xs[row * 3 + k] * ws[(batch * 3 + k) * 2 + column])
            .sum::<f32>()
    };
    let expected: Vec<f32> = (0..12)
        .map(|index| {
            let (batch, j, column) = (index / 6, (index / 2) % 3, index % 2);
            let weights: f32 = (0..3).map(|k| ws[(batch * 3 + k) * 2 + column]).sum();
            let inputs: f32 = (0..2).map(|row| xs[row * 3 + j]).sum();
            let outputs: f32 = (0..2).map(|row| y(batch, row, column)).sum();
            2.0 * (inputs * weights + outputs)
        })
        .collect();
    assert_eq!(second.to_vec::<f32>().unwrap(), expected);
}
