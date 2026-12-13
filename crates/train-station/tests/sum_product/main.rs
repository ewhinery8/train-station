//! `sum`, `sum_dims` and `product` on F32 plus typed shape sweeps: axes, keepdim, empty and both-zero extents, rank nine,
//! views, IEEE values, refusals, and signed and nonfinite seeded gradients against definitions
//! written here. `typed_shapes` covers every supported dtype, views and seeded adjoints.
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, ReduceOptions, Runtime, Tensor,
};

mod gradient;

/// One runtime per worker budget, so the reduction trees run serially and in parallel.
fn runtimes() -> Vec<Runtime> {
    [1, 4]
        .into_iter()
        .map(|workers| {
            Runtime::builder()
                .fusion(false)
                .cpu_features(CpuFeatures::detect())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap()
        })
        .collect()
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn options(dims: &[isize], keepdim: bool) -> ReduceOptions {
    ReduceOptions::new(dims.to_vec(), keepdim)
}

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

/// Quarter steps in `[-1.5, 1.5]`: every partial sum of up to 4099 of them is exact in F32.
fn dyadic(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect()
}

/// Factors `-1`, `1`, `2` and `0.5`: every partial product of up to 1221 of them is a power of
/// two inside the F32 range, so the multiply tree order cannot change the product.
fn factors(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| match index {
            _ if index % 7 == 0 => 2.0,
            _ if index % 11 == 0 => 0.5,
            _ if index % 3 == 0 => -1.0,
            _ => 1.0,
        })
        .collect()
}

/// Output shape and reduced axes of `shape` under `dims`: empty `dims` reduces every axis,
/// negative axes wrap once and `keepdim` leaves size-one axes.
fn plan(shape: &[usize], dims: &[isize], keepdim: bool) -> (Vec<usize>, Vec<bool>) {
    let rank = shape.len() as isize;
    let mut reduced = vec![dims.is_empty(); shape.len()];
    for &dim in dims {
        if rank > 0 {
            reduced[(if dim < 0 { dim + rank } else { dim }) as usize] = true;
        }
    }

    let out = shape
        .iter()
        .zip(&reduced)
        .filter_map(|(&size, &gone)| match (gone, keepdim) {
            (false, _) => Some(size),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();

    (out, reduced)
}

/// The output slot (row-major over the kept axes) of every input element, and the output count.
fn slots(shape: &[usize], reduced: &[bool]) -> (Vec<usize>, usize) {
    let outputs = shape
        .iter()
        .zip(reduced)
        .filter_map(|(&size, &gone)| (!gone).then_some(size))
        .product();

    let map = (0..shape.iter().product::<usize>())
        .map(|flat| {
            let (mut rest, mut slot, mut stride) = (flat, 0, 1);
            for axis in (0..shape.len()).rev() {
                let coordinate = rest % shape[axis];
                rest /= shape[axis];
                if !reduced[axis] {
                    slot += coordinate * stride;
                    stride *= shape[axis];
                }
            }
            slot
        })
        .collect();

    (map, outputs)
}

/// Each output's reduced elements folded in F64 from `identity` and rounded once.
fn expected_fold(
    (values, shape): (&[f32], &[usize]),
    axes: (&[isize], bool),
    (identity, fold): (f64, fn(f64, f64) -> f64),
) -> (Vec<usize>, Vec<f32>) {
    let (out_shape, reduced) = plan(shape, axes.0, axes.1);
    let (map, outputs) = slots(shape, &reduced);

    let mut folded = vec![identity; outputs];
    for (&slot, &value) in map.iter().zip(values) {
        folded[slot] = fold(folded[slot], f64::from(value));
    }

    (
        out_shape,
        folded.into_iter().map(|total| total as f32).collect(),
    )
}

fn add(left: f64, right: f64) -> f64 {
    left + right
}

fn multiply(left: f64, right: f64) -> f64 {
    left * right
}

/// Bit equality, except that two NaNs agree.
pub(crate) fn assert_bits(actual: &Tensor, shape: &[usize], expected: &[f32]) {
    assert_eq!(actual.shape(), shape);
    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "element {index}: got {:#010x}, expected {:#010x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn shape_classes() -> Vec<(&'static [usize], Vec<&'static [isize]>)> {
    vec![
        (&[], vec![&[], &[0], &[-1]]),
        (&[1], vec![&[], &[0]]),
        (&[7], vec![&[], &[0], &[-1]]),
        (
            &[2, 3],
            vec![&[], &[0], &[1], &[-2], &[0, 1], &[1, 0], &[-1, -2]],
        ),
        (
            &[2, 3, 4],
            vec![
                &[],
                &[0],
                &[2],
                &[-3],
                &[0, 2],
                &[2, 0],
                &[0, -1],
                &[1, 2],
                &[2, 0, 1],
            ],
        ),
        (&[4, 1, 3], vec![&[1], &[0, 1], &[-2, 2], &[]]),
        (&[3, 17], vec![&[0], &[1], &[]]),
        (&[37, 33], vec![&[0], &[1], &[]]),
        // Rank 9 exceeds the inline metadata rank of 8.
        (
            &[2, 1, 2, 1, 2, 1, 2, 1, 3],
            vec![&[1, 4, 8], &[0, 2, 4, 6], &[-1], &[]],
        ),
    ]
}

#[test]
fn sum_dims_matches_the_definition_for_every_axes_keepdim_and_shape_class() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes) in shape_classes() {
                let values = dyadic(shape.iter().product());
                let input = float_tensor(&values, shape);
                for dims in axes {
                    for keepdim in [false, true] {
                        let (out_shape, expected) =
                            expected_fold((&values, shape), (dims, keepdim), (0.0, add));
                        let output = input.sum_dims(&options(dims, keepdim)).unwrap();
                        assert_bits(&output, &out_shape, &expected);
                    }
                }

                // The method without options is the all-axes sum.
                let all = expected_fold((&values, shape), (&[], false), (0.0, add));
                assert_bits(&input.sum().unwrap(), &all.0, &all.1);
            }
        });
    }
}

#[test]
fn product_matches_the_definition_for_every_axes_keepdim_and_shape_class() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes) in shape_classes() {
                let values = factors(shape.iter().product());
                let input = float_tensor(&values, shape);
                for dims in axes {
                    for keepdim in [false, true] {
                        let (out_shape, expected) =
                            expected_fold((&values, shape), (dims, keepdim), (1.0, multiply));
                        let output = input.product_dims(&options(dims, keepdim)).unwrap();
                        assert_bits(&output, &out_shape, &expected);
                    }
                }
            }
        });
    }
}

#[test]
fn an_empty_reduced_domain_is_the_identity_and_an_empty_output_publishes_nothing() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let both_zero = Tensor::zeros(&[0, 0]).unwrap();
            let rows = Tensor::zeros(&[0, 3]).unwrap();
            let columns = Tensor::zeros(&[3, 0]).unwrap();

            for (input, dims, keepdim, shape, count) in [
                (&both_zero, &[][..], false, &[][..], 1),
                (&both_zero, &[0], false, &[0][..], 0),
                (&both_zero, &[0, 1], true, &[1, 1][..], 1),
                (&rows, &[], false, &[][..], 1),
                (&rows, &[0], false, &[3][..], 3),
                (&rows, &[1], false, &[0][..], 0),
                (&columns, &[1], false, &[3][..], 3),
                (&columns, &[0], true, &[1, 0][..], 0),
            ] {
                let sum = input.sum_dims(&options(dims, keepdim)).unwrap();
                assert_bits(&sum, shape, &vec![0.0; count]);
                let product = input.product_dims(&options(dims, keepdim)).unwrap();
                assert_bits(&product, shape, &vec![1.0; count]);
            }

            assert_bits(&rows.sum().unwrap(), &[], &[0.0]);
        });
    }
}

#[test]
fn misuse_is_refused_by_kind_before_any_kernel_runs() {
    let kinds = |input: &Tensor, dims: &[isize]| {
        [
            input.sum_dims(&options(dims, false)).map(|_| ()),
            input.product_dims(&options(dims, false)).map(|_| ()),
        ]
        .map(|result| result.unwrap_err().kind())
    };
    let matrix = Tensor::zeros(&[2, 3]).unwrap();
    for (input, dims, kind) in [
        (&matrix, &[2][..], ErrorKind::Index),
        (&matrix, &[-3], ErrorKind::Index),
        (&matrix, &[0, 5], ErrorKind::Index),
        (&matrix, &[1, 1], ErrorKind::Shape),
        (&matrix, &[0, -2], ErrorKind::Shape),
        (&matrix, &[0, 1, 0], ErrorKind::Shape),
    ] {
        assert_eq!(kinds(input, dims), [kind; 2], "{dims:?}");
    }
    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(kinds(&scalar, &[1]), [ErrorKind::Index; 2]);
    assert_eq!(kinds(&scalar, &[0, -1]), [ErrorKind::Shape; 2]);
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(kinds(&empty, &[2]), [ErrorKind::Index; 2]);
    assert_eq!(kinds(&empty, &[1, 1]), [ErrorKind::Shape; 2]);
    let heap_rank = Tensor::zeros(&[1, 1, 1, 1, 1, 1, 1, 1, 2]).unwrap();
    assert_eq!(kinds(&heap_rank, &[9]), [ErrorKind::Index; 2]);
    assert_eq!(kinds(&heap_rank, &[8, -1]), [ErrorKind::Shape; 2]);

    // A refused call leaves the input usable.
    assert_bits(&matrix.sum().unwrap(), &[], &[0.0]);
}

#[test]
fn nonfinite_overflow_underflow_and_signed_zero_values_follow_ieee() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for runtime in runtimes() {
        runtime.enter(|| {
            // Rows of an [8, 5] matrix: lane positions 0 to 4, at every row of the tree.
            let sum_rows: [(&[f32], f32); 9] = [
                (&[nan, 1.0, 2.0, 3.0, 4.0], nan),
                (&[1.0, 2.0, 3.0, 4.0, nan], nan),
                (&[inf, 1.0, 2.0, 3.0, 4.0], inf),
                (&[1.0, 2.0, -inf, 3.0, 4.0], -inf),
                (&[inf, 1.0, 2.0, -inf, 4.0], nan),
                (&[3.0e38, 3.0e38, 1.0, 1.0, 1.0], inf),
                (&[-3.0e38, -3.0e38, 1.0, 1.0, 1.0], -inf),
                (
                    &[f32::from_bits(1), f32::from_bits(1), 0.0, 0.0, 0.0],
                    f32::from_bits(2),
                ),
                (&[-0.0, -0.0, -0.0, -0.0, 0.0], 0.0),
            ];

            for (row, want) in sum_rows {
                let input = float_tensor(row, &[5]);
                assert_bits(&input.sum().unwrap(), &[], &[want]);
                let wide = float_tensor(row, &[1, 5]);
                assert_bits(
                    &wide.sum_dims(&options(&[1], false)).unwrap(),
                    &[1],
                    &[want],
                );
            }

            let product_rows: [(&[f32], f32); 9] = [
                (&[nan, 1.0, 2.0, 3.0, 4.0], nan),
                (&[inf, 2.0, 3.0, 4.0, 5.0], inf),
                (&[inf, -2.0, 3.0, 4.0, 5.0], -inf),
                (&[inf, 0.0, 3.0, 4.0, 5.0], nan),
                (&[0.0, 1.0, inf, 1.0, 1.0], nan),
                (&[1.0e20, 1.0e20, 1.0, 1.0, 1.0], inf),
                (&[1.0e-30, 1.0e-30, 1.0, 1.0, 1.0], 0.0),
                (&[-0.0, 1.0, 2.0, 3.0, 4.0], -0.0),
                (&[-0.0, -1.0, 2.0, 3.0, 4.0], 0.0),
            ];

            for (row, want) in product_rows {
                let input = float_tensor(row, &[5]);
                assert_bits(
                    &input.product_dims(&options(&[], false)).unwrap(),
                    &[],
                    &[want],
                );
                let wide = float_tensor(row, &[1, 5]);
                assert_bits(
                    &wide.product_dims(&options(&[1], false)).unwrap(),
                    &[1],
                    &[want],
                );
            }
        });
    }
}

#[test]
fn strided_offset_and_expanded_inputs_reduce_in_logical_order() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let stored = dyadic(24);
            let base = float_tensor(&stored, &[2, 3, 4]);
            let view = base.permute(&[2, 0, 1]).unwrap();
            let logical: Vec<f32> = (0..24)
                .map(|flat| {
                    let (first, second, third) = (flat / 6, (flat / 3) % 2, flat % 3);
                    stored[second * 12 + third * 4 + first]
                })
                .collect();

            for dims in [&[0][..], &[2], &[0, 1], &[]] {
                let expected = expected_fold((&logical, &[4, 2, 3]), (dims, false), (0.0, add));
                let output = view.sum_dims(&options(dims, false)).unwrap();
                assert_bits(&output, &expected.0, &expected.1);
            }

            let row = float_tensor(&factors(3), &[1, 3]);
            let wide = row.expand(&[4, 3]).unwrap();
            let expected_values: Vec<f32> = (0..12).map(|flat| factors(3)[flat % 3]).collect();

            for dims in [&[0][..], &[1], &[]] {
                let sum = expected_fold((&expected_values, &[4, 3]), (dims, false), (0.0, add));
                assert_bits(
                    &wide.sum_dims(&options(dims, false)).unwrap(),
                    &sum.0,
                    &sum.1,
                );
                let product =
                    expected_fold((&expected_values, &[4, 3]), (dims, false), (1.0, multiply));
                assert_bits(
                    &wide.product_dims(&options(dims, false)).unwrap(),
                    &product.0,
                    &product.1,
                );
            }
        });
    }
}

mod shape_classes;
mod typed_shapes;

#[test]
fn sum_and_product_share_bare_axis_and_options_forms() {
    let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    assert_eq!(input.sum().unwrap().to_vec::<f32>().unwrap(), [21.0]);
    assert_eq!(input.product().unwrap().to_vec::<f32>().unwrap(), [720.0]);

    let sums = input.sum_dim(-1, true).unwrap();
    let products = input.product_dim(-1, true).unwrap();
    assert_eq!(sums.shape(), &[2, 1]);
    assert_eq!(products.shape(), &[2, 1]);
    assert_eq!(sums.to_vec::<f32>().unwrap(), [6.0, 15.0]);
    assert_eq!(products.to_vec::<f32>().unwrap(), [6.0, 120.0]);

    let options = ReduceOptions::new([1], false).with_dtype(&train_station::F64_DTYPE);
    assert_eq!(
        input.sum_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [6.0, 15.0]
    );
    assert_eq!(
        input
            .product_dims(&options)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [6.0, 120.0]
    );

    let empty = Tensor::from_slice::<f32>(&[]).unwrap();
    assert_eq!(empty.sum().unwrap().to_vec::<f32>().unwrap(), [0.0]);
    assert_eq!(empty.product().unwrap().to_vec::<f32>().unwrap(), [1.0]);
}
