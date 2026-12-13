//! Public explicit-dtype contracts; executable acceptance is covered by the validation suite.

use crate::dtype::{Bf16, F16, Half};
use crate::tensor::AxisOptions;
use crate::{
    BF16_DTYPE, C64_DTYPE, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I64_DTYPE,
    NormOptions, ReduceOptions, Tensor,
};

#[test]
fn dtype_options_round_trip_without_changing_legacy_attribute_bytes() {
    let options = ReduceOptions::new([-1, 0], true);
    let legacy = options.encode();
    assert_eq!(legacy.len(), 21);
    assert_eq!(ReduceOptions::decode(&legacy).unwrap(), options);

    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &I8_DTYPE,
        &C64_DTYPE,
    ] {
        let axis = AxisOptions::new(-1).with_dtype(dtype);
        assert_eq!(AxisOptions::decode(&axis.encode()).unwrap(), axis);

        let requested = options.clone().with_dtype(dtype);
        assert_ne!(requested.encode(), legacy);
        assert_eq!(
            ReduceOptions::decode(&requested.encode()).unwrap(),
            requested
        );

        let norm = NormOptions::new(2.0, Some([-1].into()), false).with_dtype(dtype);
        assert_eq!(NormOptions::decode(&norm.encode()).unwrap(), norm);
    }

    assert_eq!(AxisOptions::new(-1).encode(), (-1i64).to_le_bytes());

    let mut invalid = legacy;
    invalid.extend([255, b'x']);
    assert_eq!(
        ReduceOptions::decode(&invalid).unwrap_err().kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn reduction_dtype_converts_integer_inputs_before_summing_or_dividing() {
    let input = Tensor::from_slice(&[16_777_217i64, -16_777_216]).unwrap();
    let options = ReduceOptions::all().with_dtype(&F32_DTYPE);

    assert_eq!(
        input.sum_dims(&options).unwrap().to_vec::<f32>().unwrap(),
        [0.0]
    );
    assert_eq!(
        input.mean_dims(&options).unwrap().to_vec::<f32>().unwrap(),
        [0.0]
    );
    assert_eq!(input.sum().unwrap().to_vec::<i64>().unwrap(), [1]);

    let options = ReduceOptions::all().with_dtype(&F64_DTYPE);
    assert_eq!(
        input.sum_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [1.0]
    );
    assert_eq!(
        input.mean_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [0.5]
    );
}

#[test]
fn requested_dtype_controls_reduction_accumulators_and_modular_integer_results() {
    let input = Tensor::from_slice(&[16_777_216.0f32, 1.0, -16_777_216.0]).unwrap();
    let options = ReduceOptions::all().with_dtype(&F64_DTYPE);

    assert_eq!(
        input.sum_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [1.0]
    );
    assert_eq!(
        input.mean_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [1.0 / 3.0]
    );

    let input = Tensor::from_slice(&[16i64, 16]).unwrap();
    assert_eq!(
        input
            .product_dims(&ReduceOptions::all().with_dtype(&I8_DTYPE))
            .unwrap()
            .to_vec::<i8>()
            .unwrap(),
        [0]
    );

    let narrowed = Tensor::from_slice(&[16_777_217.0f64, -16_777_216.0]).unwrap();
    assert_eq!(
        narrowed
            .sum_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [0.0]
    );

    let input = Tensor::from_slice(&[1.75f32, -0.75]).unwrap();
    assert_eq!(
        input
            .sum_dims(&ReduceOptions::all().with_dtype(&I64_DTYPE))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1]
    );
}

#[test]
fn dtype_reductions_follow_strides_keepdim_empty_and_singleton_shapes() {
    let input = Tensor::from_iter((1..=6).map(|value| value as f32), &[2, 3]).unwrap();
    let reversed = input.transpose(0, 1).unwrap();
    let options = ReduceOptions::new([-1], true).with_dtype(&F64_DTYPE);

    let output = reversed.sum_dims(&options).unwrap();
    assert_eq!(output.shape(), &[3, 1]);
    assert_eq!(output.to_vec::<f64>().unwrap(), [5.0, 7.0, 9.0]);

    let empty = Tensor::zeros(&[2, 0]).unwrap();
    let options = ReduceOptions::new([1], false).with_dtype(&F64_DTYPE);
    assert_eq!(
        empty.sum_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [0.0, 0.0]
    );
    assert_eq!(
        empty
            .product_dims(&options)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [1.0, 1.0]
    );
    assert!(
        empty
            .mean_dims(&options)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );

    let singleton = Tensor::scalar(-0.0f32).unwrap();
    assert_eq!(
        singleton
            .product_dims(&ReduceOptions::all().with_dtype(&F64_DTYPE))
            .unwrap()
            .to_vec::<f64>()
            .unwrap()[0]
            .to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn explicit_half_output_uses_f32_accumulation_and_one_publication_rounding() {
    let input = Tensor::from_slice(&[2048.0f32, 1.0, -2048.0]).unwrap();
    let output = input
        .sum_dims(&ReduceOptions::all().with_dtype(&F16_DTYPE))
        .unwrap();
    assert_eq!(output.to_vec::<F16>().unwrap(), [F16::from_f32(1.0)]);

    let input = Tensor::from_slice(&[F16::from_f32(1.0), F16::from_f32(2.0)]).unwrap();
    assert_eq!(
        input
            .sum_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [3.0]
    );

    let input = Tensor::from_slice(&[Bf16::from_f32(1.0), Bf16::from_f32(2.0)]).unwrap();
    assert_eq!(
        input
            .mean_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.5]
    );
}

#[test]
fn requested_scan_dtype_rounds_inputs_before_the_ordered_carry() {
    let input = Tensor::from_slice(&[16_777_217i64, -16_777_216, 2]).unwrap();
    let options = AxisOptions::new(-1).with_dtype(&F32_DTYPE);

    assert_eq!(
        input
            .cumsum_with(&options)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [16_777_216.0, 0.0, 2.0]
    );

    let input = Tensor::from_slice(&[0.5f32, 2.0, 3.0]).unwrap();
    let options = AxisOptions::new(0).with_dtype(&F64_DTYPE);
    assert_eq!(
        input
            .cumprod_with(&options)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [0.5, 1.0, 3.0]
    );

    let empty = Tensor::zeros(&[2, 0]).unwrap();
    assert!(
        empty
            .cumsum_with(&AxisOptions::new(1).with_dtype(&F64_DTYPE))
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        empty
            .cumsum_with(&AxisOptions::new(2).with_dtype(&F64_DTYPE))
            .expect_err("refusal")
            .kind(),
        ErrorKind::Index
    );
}

#[test]
fn axis_dtype_omission_preserves_the_existing_scan_and_softmax_paths() {
    let input = Tensor::from_slice(&[-0.0f32, 0.25, 0.5, 0.75]).unwrap();
    let axis = AxisOptions::new(0);

    let pairs = [
        (input.cumsum(0).unwrap(), input.cumsum_with(&axis).unwrap()),
        (
            input.cumprod(0).unwrap(),
            input.cumprod_with(&axis).unwrap(),
        ),
        (
            input.softmax(0).unwrap(),
            input.softmax_with(&axis).unwrap(),
        ),
        (
            input.log_softmax(0).unwrap(),
            input.log_softmax_with(&axis).unwrap(),
        ),
    ];

    for (legacy, explicit) in pairs {
        assert_eq!(
            legacy
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            explicit
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn dtype_normalizations_cover_finite_extremes_nonfinite_and_empty_rows() {
    let input = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
    let output = input
        .norm_dims(&NormOptions::new(2.0, None, false).with_dtype(&F64_DTYPE))
        .unwrap();
    assert_eq!(output.to_vec::<f64>().unwrap(), [5.0]);

    let equal = Tensor::from_slice(&[1000i64, 1000]).unwrap();
    let axis = AxisOptions::new(0).with_dtype(&F64_DTYPE);
    assert_eq!(
        equal.softmax_with(&axis).unwrap().to_vec::<f64>().unwrap(),
        [0.5, 0.5]
    );
    assert_eq!(
        equal
            .log_softmax_with(&axis)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [-2.0f64.ln(), -2.0f64.ln()]
    );

    for values in [
        [f32::NAN, 1.0],
        [f32::INFINITY, 1.0],
        [f32::NEG_INFINITY; 2],
    ] {
        let input = Tensor::from_slice(&values).unwrap();
        for result in [
            input.softmax_with(&axis).unwrap(),
            input.log_softmax_with(&axis).unwrap(),
        ] {
            assert!(
                result
                    .to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_nan())
            );
        }
    }

    let empty = Tensor::zeros(&[0]).unwrap();
    assert!(
        empty
            .softmax_with(&axis)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .is_empty()
    );
    assert!(
        empty
            .log_softmax_with(&axis)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn half_reductions_publish_half_and_keep_the_f32_total_on_request() {
    check_half::<F16>(&F16_DTYPE);
    check_half::<Bf16>(&BF16_DTYPE);
}

fn check_half<H: crate::dtype::Element + Half + PartialEq + std::fmt::Debug>(dtype: &crate::Dtype) {
    let cancelled =
        Tensor::from_slice(&[H::narrow(2048.0), H::narrow(1.0), H::narrow(-2048.0)]).unwrap();
    assert_eq!(cancelled.sum().unwrap().dtype(), dtype);
    assert_eq!(
        cancelled.sum().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(1.0)]
    );
    assert_eq!(
        cancelled
            .sum_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0]
    );

    let ones = vec![H::narrow(1.0); 4096];
    let long = Tensor::from_slice(&ones).unwrap();
    assert_eq!(
        long.sum().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(4096.0)]
    );

    let pair = Tensor::from_slice(&[H::narrow(1.0), H::narrow(3.0)]).unwrap();
    assert_eq!(
        pair.mean().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(2.0)]
    );
    assert_eq!(
        pair.mean_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [2.0]
    );

    let factors = Tensor::from_slice(&[H::narrow(2.0), H::narrow(4.0)]).unwrap();
    assert_eq!(
        factors.product().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(8.0)]
    );

    let empty = Tensor::zeros_for(&[0], dtype).unwrap();
    assert_eq!(
        empty.sum().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(0.0)]
    );
    assert!(
        empty.mean().unwrap().to_vec::<H>().unwrap()[0]
            .widen()
            .is_nan()
    );
    assert!(
        empty
            .mean_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .is_nan()
    );
    assert_eq!(
        empty.product().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(1.0)]
    );
}

#[test]
fn operations_without_the_argument_refuse_a_requested_dtype_instead_of_dropping_it() {
    let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let options = ReduceOptions::all().with_dtype(&F64_DTYPE);

    for result in [
        input.min_dims(&options),
        input.max_dims(&options),
        input.logsumexp_dims(&options),
    ] {
        assert_eq!(result.expect_err("refusal").kind(), ErrorKind::Dtype);
    }
}
