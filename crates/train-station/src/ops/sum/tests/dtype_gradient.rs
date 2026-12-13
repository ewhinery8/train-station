//! Seeded explicit-dtype gradient and operation-wiring contracts.

use crate::dtype::{Bf16, C64, F16, Half};
use crate::tensor::AxisOptions;
use crate::{
    BF16_DTYPE, BackwardOptions, C64_DTYPE, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I64_DTYPE,
    NormOptions, ReduceOptions, Tensor,
};

#[test]
fn explicit_dtype_sum_mean_product_and_scan_vjps_return_the_primal_dtype() {
    let options = ReduceOptions::all().with_dtype(&F64_DTYPE);
    let input = Tensor::from_slice(&[2.0f32, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    for (output, expected) in [
        (input.sum_dims(&options).unwrap(), [2.0, 2.0]),
        (input.mean_dims(&options).unwrap(), [1.0, 1.0]),
        (input.product_dims(&options).unwrap(), [6.0, 4.0]),
    ] {
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(2.0f64).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        input.zero_grad().unwrap();
    }

    let axis = AxisOptions::new(0).with_dtype(&F64_DTYPE);
    input
        .cumsum_with(&axis)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[2.0f64, 5.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [7.0, 5.0]);
    input.zero_grad().unwrap();

    input
        .cumprod_with(&axis)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[2.0f64, 5.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [17.0, 10.0]);
}

#[test]
fn dtype_product_backward_handles_single_and_repeated_zeros() {
    for (values, expected) in [
        ([0.0f32, 2.0, 3.0], [12.0, 0.0, 0.0]),
        ([0.0, 0.0, 3.0], [0.0; 3]),
    ] {
        let input = Tensor::from_slice(&values)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        input
            .product_dims(&ReduceOptions::all().with_dtype(&F64_DTYPE))
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(2.0f64).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);
    }
}

#[test]
fn dtype_softmax_and_norm_seeded_vjps_restore_f32() {
    let input = Tensor::from_slice(&[0.0f32, 0.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let axis = AxisOptions::new(0).with_dtype(&F64_DTYPE);
    for (output, expected) in [
        (input.softmax_with(&axis).unwrap(), [-0.5, 0.5]),
        (input.log_softmax_with(&axis).unwrap(), [-1.0, 1.0]),
    ] {
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[1.0f64, 3.0]).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        input.zero_grad().unwrap();
    }

    let input = Tensor::from_slice(&[3.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .norm_dims(&NormOptions::new(2.0, None, false).with_dtype(&F64_DTYPE))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(2.0f64).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [1.2, 1.6]);
}

#[test]
fn complex_dtype_requests_preserve_components_and_seeded_scan_gradients() {
    let input = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input
        .sum_dims(&ReduceOptions::all().with_dtype(&C64_DTYPE))
        .unwrap();
    assert_eq!(output.to_vec::<C64>().unwrap(), [C64::new(3.0, 0.0)]);

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(2.0, 3.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);
    input.zero_grad().unwrap();

    input
        .cumprod_with(&AxisOptions::new(0).with_dtype(&C64_DTYPE))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(1.0, 0.0), C64::new(3.0, 0.0)]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [7.0, 3.0]);
}

#[test]
fn requested_integral_outputs_detach_and_nonfloating_mean_is_refused() {
    let input = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = input
        .sum_dims(&ReduceOptions::all().with_dtype(&I64_DTYPE))
        .unwrap();
    assert!(output.track().is_none());

    let direct = input
        .apply(crate::ops::sum::SumDims::new(
            ReduceOptions::all().with_dtype(&I64_DTYPE),
        ))
        .unwrap();
    assert!(direct.track().is_none());
    assert_eq!(
        input
            .mean_dims(&ReduceOptions::all().with_dtype(&I64_DTYPE))
            .expect_err("refusal")
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        input
            .softmax_with(&AxisOptions::new(0).with_dtype(&I64_DTYPE))
            .expect_err("refusal")
            .kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn option_bearing_operation_types_honor_requested_dtype() {
    let input = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    let options = ReduceOptions::new([0], true).with_dtype(&F64_DTYPE);

    assert_eq!(
        input
            .apply(crate::ops::sum::SumDims::new(options.clone()))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [5.0]
    );
    assert_eq!(
        input
            .apply(crate::ops::mean::Mean::new(options.clone()))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [2.5]
    );
    assert_eq!(
        input
            .apply(crate::ops::product::Product::new(options))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [6.0]
    );
    assert_eq!(
        input
            .apply(crate::ops::norm::Norm::new(
                NormOptions::new(1.0, None, false).with_dtype(&F64_DTYPE)
            ))
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [5.0]
    );
}

#[test]
fn requested_norm_operation_vjp_keeps_the_original_input_dtype() {
    let input = Tensor::from_slice(&[3.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .apply(crate::ops::norm::Norm::new(
            NormOptions::new(2.0, None, false).with_dtype(&F64_DTYPE),
        ))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(2.0f64).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), [1.2, 1.6]);
}

#[test]
fn half_default_vjps_widen_the_seed_and_round_once() {
    check_half_vjp::<F16>(&F16_DTYPE);
    check_half_vjp::<Bf16>(&BF16_DTYPE);
}

fn check_half_vjp<H: crate::dtype::Element + Half + PartialEq + std::fmt::Debug>(
    dtype: &crate::Dtype,
) {
    let input = Tensor::from_slice(&[H::narrow(2.0), H::narrow(4.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .sum()
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(H::narrow(3.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().dtype(), dtype);
    assert_eq!(
        input.grad().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(3.0), H::narrow(3.0)]
    );
    input.zero_grad().unwrap();

    input
        .mean()
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(H::narrow(2.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(1.0), H::narrow(1.0)]
    );
    input.zero_grad().unwrap();

    input
        .product()
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(H::narrow(1.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(4.0), H::narrow(2.0)]
    );
    input.zero_grad().unwrap();

    input
        .sum_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(2.0f32).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<H>().unwrap(),
        [H::narrow(2.0), H::narrow(2.0)]
    );
}

#[test]
fn dtype_cumsum_casts_the_cotangent_before_the_reverse_scan() {
    let input = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .cumsum_with(&AxisOptions::new(0).with_dtype(&F64_DTYPE))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[16_777_217.0f64, -16_777_216.0]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, -16_777_216.0]
    );
}
