//! `matmul` F32 gradients across the rank forms (vector, matrix, batched, broadcast batch, empty
//! batch and contraction): every requested demand with signed and nonfinite seeds against an
//! independent per-batch definition with broadcast reduction.
use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BF16_DTYPE, BackwardOptions, BuiltinCpuProvider, C64_DTYPE, C128, C128_DTYPE, Dtype, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, Runtime, Tensor,
};

/// `(left shape, right shape)`; rank 1 operands are the vector forms.
const FORMS: [(&[usize], &[usize]); 16] = [
    (&[3], &[3]),
    (&[3], &[3, 2]),
    (&[2, 3], &[3]),
    (&[2, 3], &[3, 4]),
    (&[2, 2, 3], &[3, 4]),
    (&[3], &[2, 3, 4]),
    (&[2, 3], &[4, 3, 2]),
    (&[2, 1, 2, 3], &[3, 3, 2]),
    (&[1, 2, 3], &[2, 3, 2]),
    (&[0, 2, 3], &[3, 4]),
    (&[1, 2, 3], &[0, 3, 2]),
    (&[2, 3, 0], &[0, 4]),
    (&[0], &[0]),
    (&[64, 1], &[1, 64]),
    (&[65, 65], &[65, 65]),
    (&[2, 65, 65], &[65, 65]),
];

fn dyadic(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 7 + seed * 5) % 16) as f32 - 8.0) * 0.25)
        .collect()
}

fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

/// Operand promoted to `(batch dims, rows, columns)`; the left vector is a row, the right a column.
fn promote(shape: &[usize], left: bool) -> (Vec<usize>, usize, usize) {
    match (shape.len(), left) {
        (1, true) => (vec![], 1, shape[0]),
        (1, false) => (vec![], shape[0], 1),
        _ => (
            shape[..shape.len() - 2].to_vec(),
            shape[shape.len() - 2],
            shape[shape.len() - 1],
        ),
    }
}

/// Flat index into an operand's batch for flat output batch index `flat` over `out` dims.
fn operand_batch(flat: usize, out: &[usize], dims: &[usize]) -> usize {
    let (mut rest, mut index, mut stride) = (flat, 0, 1);

    for axis in (0..out.len()).rev() {
        let coordinate = rest % out[axis].max(1);
        rest /= out[axis].max(1);
        let from_end = out.len() - axis;

        if from_end <= dims.len() {
            let dim = dims[dims.len() - from_end];
            index += if dim == 1 { 0 } else { coordinate } * stride;
            stride *= dim;
        }
    }

    index
}

/// Left values, right values and seed of one call.
struct Data<'a> {
    left: &'a [f32],
    right: &'a [f32],
    seed: &'a [f32],
}

fn definition(data: &Data, shapes: (&[usize], &[usize])) -> [Vec<f32>; 2] {
    let (left_dims, rows, inner) = promote(shapes.0, true);
    let (right_dims, _, columns) = promote(shapes.1, false);
    let batch_rank = left_dims.len().max(right_dims.len());

    let out: Vec<usize> = (0..batch_rank)
        .map(|axis| {
            let pick = |dims: &[usize]| {
                (axis + dims.len() >= batch_rank).then(|| dims[axis + dims.len() - batch_rank])
            };
            match (pick(&left_dims), pick(&right_dims)) {
                (Some(1), Some(other)) => other,
                (Some(extent), _) | (None, Some(extent)) => extent,
                (None, None) => 1,
            }
        })
        .collect();

    let mut left_gradient = vec![0.0f32; data.left.len()];
    let mut right_gradient = vec![0.0f32; data.right.len()];
    for batch in 0..out.iter().product::<usize>() {
        let left = operand_batch(batch, &out, &left_dims) * rows * inner;
        let right = operand_batch(batch, &out, &right_dims) * inner * columns;

        for row in 0..rows {
            for column in 0..columns {
                let cotangent = data.seed[(batch * rows + row) * columns + column];
                for term in 0..inner {
                    left_gradient[left + row * inner + term] +=
                        cotangent * data.right[right + term * columns + column];
                    right_gradient[right + term * columns + column] +=
                        data.left[left + row * inner + term] * cotangent;
                }
            }
        }
    }

    [left_gradient, right_gradient]
}

fn same(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");

    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{label}: element {index}: got {got}, expected {want}"
        );
    }
}

fn runtimes() -> Vec<Runtime> {
    [1, 4]
        .into_iter()
        .map(|workers| {
            Runtime::builder()
                .fusion(false)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap()
        })
        .collect()
}

#[test]
fn every_demand_of_every_rank_form_receives_the_per_batch_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &(left_shape, right_shape)) in FORMS.iter().enumerate() {
                let left_values = dyadic(left_shape.iter().product(), 1);
                let right_values = dyadic(right_shape.iter().product(), 2);
                let probe = tensor(&left_values, left_shape)
                    .matmul(&tensor(&right_values, right_shape))
                    .unwrap();
                let outputs = probe.numel();

                for seed_class in 0..4 {
                    let mut seed: Vec<f32> =
                        dyadic(outputs, 3).iter().map(|value| value + 0.5).collect();

                    match seed_class {
                        1 => seed.iter_mut().step_by(3).for_each(|lane| *lane = f32::NAN),
                        2 => seed
                            .iter_mut()
                            .step_by(2)
                            .for_each(|lane| *lane = f32::NEG_INFINITY),
                        3 => seed.iter_mut().for_each(|lane| *lane = -0.0),
                        _ => {}
                    }

                    let data = Data {
                        left: &left_values,
                        right: &right_values,
                        seed: &seed,
                    };
                    let [want_left, want_right] = definition(&data, (left_shape, right_shape));

                    for (mask, demand) in [[true, false], [false, true], [true, true]]
                        .into_iter()
                        .enumerate()
                    {
                        let label = format!("form {index} seed {seed_class} demand {mask}");
                        let left = tensor(&left_values, left_shape)
                            .requires_grad(demand[0])
                            .unwrap();
                        let right = tensor(&right_values, right_shape)
                            .requires_grad(demand[1])
                            .unwrap();
                        let output = left.matmul(&right).unwrap();

                        output
                            .backward_with(
                                BackwardOptions::new()
                                    .with_seed(tensor(&seed, output.shape()))
                                    .with_retain(false),
                            )
                            .unwrap();

                        assert_eq!(left.grad().is_some(), demand[0], "{label}: left state");
                        assert_eq!(right.grad().is_some(), demand[1], "{label}: right state");

                        if let Some(grad) = left.grad() {
                            assert_eq!(grad.shape(), left_shape, "{label}: left shape");
                            same(&label, &grad.to_vec::<f32>().unwrap(), &want_left);
                        }
                        if let Some(grad) = right.grad() {
                            assert_eq!(grad.shape(), right_shape, "{label}: right shape");
                            same(&label, &grad.to_vec::<f32>().unwrap(), &want_right);
                        }
                    }
                }
            }
        });
    }
}

const FLOAT_DTYPES: [&Dtype; 6] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
];

fn typed(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    tensor(values, shape).cast(dtype).unwrap()
}

fn assert_typed(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype().identity(), expected.dtype().identity());
    assert_eq!(
        actual.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap(),
        expected
            .cast(&C128_DTYPE)
            .unwrap()
            .to_vec::<C128>()
            .unwrap()
    );
}

fn forward_definition(data: &Data, shapes: (&[usize], &[usize])) -> (Vec<usize>, Vec<f32>) {
    let (left_dims, rows, inner) = promote(shapes.0, true);
    let (right_dims, _, columns) = promote(shapes.1, false);
    let rank = left_dims.len().max(right_dims.len());

    let mut batch = vec![1; rank];
    for dims in [&left_dims, &right_dims] {
        for (axis, &extent) in dims.iter().enumerate() {
            let slot = rank - dims.len() + axis;
            if batch[slot] == 1 {
                batch[slot] = extent;
            }
        }
    }

    let mut values = Vec::new();
    for index in 0..batch.iter().product::<usize>() {
        let left = operand_batch(index, &batch, &left_dims) * rows * inner;
        let right = operand_batch(index, &batch, &right_dims) * inner * columns;

        for row in 0..rows {
            for column in 0..columns {
                let mut sum = 0.0;
                for term in 0..inner {
                    sum += data.left[left + row * inner + term]
                        * data.right[right + term * columns + column];
                }
                values.push(sum);
            }
        }
    }

    if shapes.0.len() > 1 {
        batch.push(rows);
    }
    if shapes.1.len() > 1 {
        batch.push(columns);
    }

    (batch, values)
}

#[test]
fn every_float_dtype_checks_vector_broadcast_empty_and_heap_rank_forward_and_vjp() {
    let heap = (&[2, 1, 2, 1, 1, 1, 1, 2, 3][..], &[1, 3, 2][..]);
    for runtime in runtimes() {
        runtime.enter(|| {
            for dtype in FLOAT_DTYPES {
                for &(left_shape, right_shape) in FORMS[..13].iter().chain([heap].iter()) {
                    let left_values = dyadic(left_shape.iter().product(), 1);
                    let right_values = dyadic(right_shape.iter().product(), 2);
                    let mut data = Data {
                        left: &left_values,
                        right: &right_values,
                        seed: &[],
                    };

                    let (shape, values) = forward_definition(&data, (left_shape, right_shape));
                    let seed = dyadic(values.len(), 3);
                    data.seed = &seed;
                    let gradients = definition(&data, (left_shape, right_shape));

                    let left = typed(&left_values, left_shape, dtype)
                        .requires_grad(true)
                        .unwrap();
                    let right = typed(&right_values, right_shape, dtype)
                        .requires_grad(true)
                        .unwrap();
                    let output = left.matmul(&right).unwrap();

                    assert_typed(&output, &typed(&values, &shape, dtype));
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(typed(&seed, &shape, dtype))
                                .with_retain(false),
                        )
                        .unwrap();

                    for (primal, expected) in [&left, &right].into_iter().zip(gradients) {
                        assert_typed(
                            &primal.grad().unwrap(),
                            &typed(&expected, primal.shape(), dtype),
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn an_expanded_heap_rank_operand_accumulates_at_the_stored_leaf_in_every_float_dtype() {
    let shape = &[2, 1, 2, 1, 1, 1, 1, 2, 3];
    let stored = dyadic(6, 1);
    let logical: Vec<f32> = stored.iter().copied().cycle().take(24).collect();
    let right_values = dyadic(6, 2);
    for dtype in FLOAT_DTYPES {
        let left = typed(&stored, &[1, 2, 3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = typed(&right_values, &[3, 2], dtype)
            .requires_grad(true)
            .unwrap();
        let output = left.expand(shape).unwrap().matmul(&right).unwrap();
        let seed = dyadic(output.numel(), 3);
        let data = Data {
            left: &logical,
            right: &right_values,
            seed: &seed,
        };

        let (expected_shape, expected) = forward_definition(&data, (shape, &[3, 2]));
        assert_typed(&output, &typed(&expected, &expected_shape, dtype));

        let [left_gradient, right_gradient] = definition(&data, (shape, &[3, 2]));
        let mut accumulated = vec![0.0; 6];
        for (index, value) in left_gradient.into_iter().enumerate() {
            accumulated[index % 6] += value;
        }

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(typed(&seed, output.shape(), dtype))
                    .with_retain(false),
            )
            .unwrap();

        assert_typed(
            &left.grad().unwrap(),
            &typed(&accumulated, left.shape(), dtype),
        );
        assert_typed(
            &right.grad().unwrap(),
            &typed(&right_gradient, right.shape(), dtype),
        );
    }
}

#[test]
fn every_integer_dtype_broadcasts_batches_through_heap_rank_and_expanded_operands() {
    use train_station::{
        I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE,
        U64_DTYPE, U128_DTYPE,
    };

    let shape = &[2, 1, 2, 1, 1, 1, 1, 2, 3];
    let stored = [1.0, 2.0, 3.0, 3.0, 2.0, 1.0];
    let logical: Vec<f32> = stored.into_iter().cycle().take(24).collect();
    let right_values = [2.0, 1.0, 1.0, 2.0, 2.0, 3.0];

    let data = Data {
        left: &logical,
        right: &right_values,
        seed: &[],
    };
    let (output_shape, expected) = forward_definition(&data, (shape, &[3, 2]));

    for dtype in [
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &U16_DTYPE,
        &I32_DTYPE,
        &U32_DTYPE,
        &I64_DTYPE,
        &U64_DTYPE,
        &I128_DTYPE,
        &U128_DTYPE,
    ] {
        let right = typed(&right_values, &[3, 2], dtype);
        for left in [
            typed(&logical, shape, dtype),
            typed(&stored, &[1, 2, 3], dtype).expand(shape).unwrap(),
        ] {
            assert_typed(
                &left.matmul(&right).unwrap(),
                &typed(&expected, &output_shape, dtype),
            );
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_matrix_shapes_do_not_multiply_a_nonempty_prefix_in_forward_or_vjp() {
    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in FLOAT_DTYPES {
        let left = typed(&[], &shape, dtype).requires_grad(true).unwrap();
        let right = typed(&[], &[0, 0], dtype).requires_grad(true).unwrap();
        let output = left.matmul(&right).unwrap();
        assert_typed(&output, &typed(&[], &shape, dtype));

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(typed(&[], &shape, dtype))
                    .with_retain(false),
            )
            .unwrap();

        assert_typed(&left.grad().unwrap(), &typed(&[], &shape, dtype));
        assert_typed(&right.grad().unwrap(), &typed(&[], &[0, 0], dtype));
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_integer_matrix_shapes_do_not_multiply_a_nonempty_prefix() {
    use train_station::{
        I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE,
        U64_DTYPE, U128_DTYPE,
    };

    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in [
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &U16_DTYPE,
        &I32_DTYPE,
        &U32_DTYPE,
        &I64_DTYPE,
        &U64_DTYPE,
        &I128_DTYPE,
        &U128_DTYPE,
    ] {
        let left = typed(&[], &shape, dtype);
        let right = typed(&[], &[0, 0], dtype);
        assert_typed(&left.matmul(&right).unwrap(), &typed(&[], &shape, dtype));
    }
}
