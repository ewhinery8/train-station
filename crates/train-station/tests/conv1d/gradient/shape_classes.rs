//! The existing geometric definition also checks every admitted storage dtype.

use train_station::{
    BF16_DTYPE, BackwardOptions, C64_DTYPE, C128, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, U8_DTYPE,
};

use crate::{FORMS, float_tensor};

const FLOAT_DTYPES: [&Dtype; 6] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
];
const INTEGER_DTYPES: [&Dtype; 5] = [&I8_DTYPE, &U8_DTYPE, &I16_DTYPE, &I32_DTYPE, &I64_DTYPE];

fn typed(values: &[f32], shape: &[usize], (dtype, imaginary): (&Dtype, f64)) -> Tensor {
    if imaginary == 0.0 {
        return float_tensor(values, shape).cast(dtype).unwrap();
    }
    Tensor::from_iter(
        values
            .iter()
            .map(|&value| C128::new(f64::from(value), f64::from(value) * imaginary)),
        shape,
    )
    .unwrap()
    .cast(dtype)
    .unwrap()
}

fn assert_typed(actual: &Tensor, values: &[f32], imaginary: f64) {
    let expected = typed(values, actual.shape(), (actual.dtype(), imaginary));
    assert_eq!(
        actual.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap(),
        expected
            .cast(&C128_DTYPE)
            .unwrap()
            .to_vec::<C128>()
            .unwrap()
    );
}

fn check(dtype: &Dtype, index: usize, integer: bool) {
    let mut problem = super::dyadic_problem(&FORMS[index], 7);
    if integer {
        for values in [&mut problem.input.1, &mut problem.weight.1]
            .into_iter()
            .chain(problem.bias.iter_mut())
        {
            for (position, value) in values.iter_mut().enumerate() {
                *value = if position % 2 == 0 { 0.0 } else { 1.0 };
            }
        }
    }

    let make = |values: &[f32], shape: &[usize]| {
        typed(values, shape, (dtype, 0.0))
            .requires_grad(!integer)
            .unwrap()
    };

    let input = make(&problem.input.1, &problem.input.0);
    let weight = make(&problem.weight.1, &problem.weight.0);
    let bias = problem
        .bias
        .as_ref()
        .map(|values| make(values, &[values.len()]));

    let output = input
        .conv1d(&weight, bias.as_ref(), problem.options)
        .unwrap();

    let (shape, bits) = problem.expected();
    assert_eq!(output.shape(), shape);
    assert_eq!(output.dtype().identity(), dtype.identity());
    assert_typed(
        &output,
        &bits.into_iter().map(f32::from_bits).collect::<Vec<_>>(),
        0.0,
    );

    if integer {
        return;
    }

    let seed = super::dyadic(output.numel(), 13);
    let imaginary = if [C64_DTYPE.identity(), C128_DTYPE.identity()].contains(&dtype.identity()) {
        0.5
    } else {
        0.0
    };
    let gradients = super::reference(&problem, &seed);
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(typed(&seed, &shape, (dtype, imaginary)))
                .with_retain(false),
        )
        .unwrap();

    for (primal, expected) in [Some(&input), Some(&weight), bias.as_ref()]
        .into_iter()
        .zip(gradients)
    {
        if let Some(primal) = primal {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.shape(), primal.shape());
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_typed(&gradient, &expected, imaginary);
        }
    }
}

#[test]
fn every_dtype_checks_unbatched_stride_dilation_depthwise_same_padding_and_empty_shapes() {
    for dtype in FLOAT_DTYPES {
        for index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 14, 26, 28, 29] {
            check(dtype, index, false);
        }
    }
    for dtype in INTEGER_DTYPES {
        for index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 14, 26, 28, 29] {
            check(dtype, index, true);
        }
    }
}

#[test]
fn every_dtype_refuses_rank_zero_and_rank_nine_convolution_inputs() {
    for dtype in FLOAT_DTYPES.into_iter().chain(INTEGER_DTYPES) {
        let weight = typed(&[1.0], &[1, 1, 1], (dtype, 0.0));
        for shape in [&[][..], &[1; 9][..]] {
            let input = typed(&[1.0], shape, (dtype, 0.0));
            assert_eq!(
                input
                    .conv1d(&weight, None, crate::DEFAULT)
                    .map(|_| ())
                    .unwrap_err()
                    .kind(),
                ErrorKind::Shape
            );
        }
    }
}
