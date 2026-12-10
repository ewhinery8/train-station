//! Analytic edge fixtures for the S17.33 representative conversion pairs.

use crate::dtype::{Dtype, F16};
use crate::tensor::AxisOptions;
use crate::{F32_DTYPE, F64_DTYPE, NormOptions, ReduceOptions, Tensor};

fn ones(pair: usize, count: usize) -> (Tensor, &'static Dtype) {
    match pair {
        0 => (
            Tensor::from_iter(std::iter::repeat_n(1.0f32, count), &[count]).unwrap(),
            &F64_DTYPE,
        ),
        1 => (
            Tensor::from_iter(std::iter::repeat_n(1i64, count), &[count]).unwrap(),
            &F32_DTYPE,
        ),
        _ => (
            Tensor::from_iter(std::iter::repeat_n(F16::from_f32(1.0), count), &[count]).unwrap(),
            &F32_DTYPE,
        ),
    }
}

fn values(output: Tensor) -> Vec<f64> {
    output.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

#[test]
fn representative_dtype_pairs_cover_empty_singleton_tile_tail_and_block_tail() {
    for pair in 0..3 {
        for count in [0, 1, 65, 1025] {
            let (input, dtype) = ones(pair, count);
            let options = ReduceOptions::all().with_dtype(dtype);
            let axis = AxisOptions::new(0).with_dtype(dtype);

            assert_eq!(values(input.sum_dims(&options).unwrap()), [count as f64]);
            assert_eq!(values(input.product_dims(&options).unwrap()), [1.0]);

            let mean = values(input.mean_dims(&options).unwrap())[0];
            assert!(if count == 0 {
                mean.is_nan()
            } else {
                mean == 1.0
            });
            assert_eq!(
                values(input.cumsum_with(&axis).unwrap()),
                (1..=count).map(|index| index as f64).collect::<Vec<_>>()
            );
            assert_eq!(values(input.cumprod_with(&axis).unwrap()), vec![1.0; count]);

            let tolerance = if pair == 0 { 1e-12 } else { 1e-5 };
            let norm = values(
                input
                    .norm_dims(&NormOptions::new(2.0, None, false).with_dtype(dtype))
                    .unwrap(),
            )[0];

            assert!((norm - (count as f64).sqrt()).abs() <= tolerance);

            for (output, expected) in [
                (input.softmax_with(&axis).unwrap(), 1.0 / count as f64),
                (input.log_softmax_with(&axis).unwrap(), -(count as f64).ln()),
            ] {
                let result = values(output);
                assert_eq!(result.len(), count);
                assert!(
                    result
                        .iter()
                        .all(|value| (value - expected).abs() <= tolerance)
                );
            }
        }
    }
}

#[test]
fn floating_dtype_pairs_cover_nonfinite_reduction_and_scan_inputs() {
    for half in [false, true] {
        for special in [f32::NAN, f32::INFINITY] {
            let (input, dtype) = if half {
                (
                    Tensor::from_slice(&[F16::from_f32(special), F16::from_f32(1.0)]).unwrap(),
                    &F32_DTYPE,
                )
            } else {
                (Tensor::from_slice(&[special, 1.0]).unwrap(), &F64_DTYPE)
            };

            let options = ReduceOptions::all().with_dtype(dtype);
            let axis = AxisOptions::new(0).with_dtype(dtype);

            let outputs = [
                input.sum_dims(&options).unwrap(),
                input.mean_dims(&options).unwrap(),
                input.product_dims(&options).unwrap(),
                input.cumsum_with(&axis).unwrap(),
                input.cumprod_with(&axis).unwrap(),
                input
                    .norm_dims(&NormOptions::new(2.0, None, false).with_dtype(dtype))
                    .unwrap(),
            ];

            for output in outputs {
                assert!(values(output).iter().all(|value| if special.is_nan() {
                    value.is_nan()
                } else {
                    *value == f64::INFINITY
                }));
            }
        }
    }
}
