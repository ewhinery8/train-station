//! Native F64 reductions use exact dyadic value and derivative oracles.

use crate::kernel::{Kernel, KernelSignature};
use crate::operation::{Operation, TensorSpec};
use crate::ops::{
    mean::Mean,
    product::Product,
    sum::SumDims,
    sum::kernels::dtyped::{MEAN, PRODUCT, SUM},
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, ReduceOptions, Tensor};

fn reduce(input: &Tensor, kind: u8, options: &ReduceOptions) -> Tensor {
    match kind {
        MEAN => input.mean_dims(options),
        PRODUCT => input.product_dims(options),
        SUM => input.sum_dims(options),
        _ => unreachable!(),
    }
    .unwrap()
}

#[test]
fn native_f64_reductions_match_exact_values_and_nonuniform_primal_dtype_vjps() {
    for keepdim in [false, true] {
        for (kind, expected, derivative) in [
            (MEAN, [3.0, 3.5], [0.25, 0.25, -0.375, -0.375]),
            (PRODUCT, [8.0, -8.0], [2.0, 1.0, -6.0, 0.75]),
            (SUM, [6.0, 7.0], [0.5, 0.5, -0.75, -0.75]),
        ] {
            let input = Tensor::from_iter([2.0f64, 4.0, -1.0, 8.0], &[2, 2])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let options = ReduceOptions::new([1], keepdim);
            let output = reduce(&input, kind, &options);

            assert_eq!(output.dtype(), &crate::F64_DTYPE);
            assert_eq!(output.to_vec::<f64>().unwrap(), expected);

            let shape: &[usize] = if keepdim { &[2, 1] } else { &[2] };
            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter([0.5f64, -0.75], shape).unwrap()),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.dtype(), input.dtype());
            assert_eq!(gradient.shape(), input.shape());
            assert_eq!(gradient.device(), input.device());
            assert_eq!(gradient.to_vec::<f64>().unwrap(), derivative);
        }
    }
}

#[test]
fn native_f64_reductions_handle_empty_domains_and_broadcast_inputs() {
    for kind in [MEAN, PRODUCT, SUM] {
        let input = Tensor::from_iter(std::iter::empty::<f64>(), &[2, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = ReduceOptions::new([1], false);
        let output = reduce(&input, kind, &options);
        let values = output.to_vec::<f64>().unwrap();

        if kind == MEAN {
            assert!(values.iter().all(|value| value.is_nan()));
        } else {
            assert_eq!(values, [if kind == PRODUCT { 1.0 } else { 0.0 }; 2]);
        }

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[0.5f64, -0.75]).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(input.grad().unwrap().shape(), &[2, 0]);
        assert!(input.grad().unwrap().to_vec::<f64>().unwrap().is_empty());

        let input = Tensor::from_iter([2.0f64, -1.0], &[2, 1])
            .unwrap()
            .expand(&[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = reduce(&input, kind, &options);
        let expected = match kind {
            MEAN => [2.0, -1.0],
            PRODUCT => [8.0, -1.0],
            _ => [6.0, -3.0],
        };
        assert_eq!(output.to_vec::<f64>().unwrap(), expected);

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[1.5f64, -3.0]).unwrap()),
                retain: false,
            })
            .unwrap();

        let derivative = match kind {
            MEAN => [0.5, -1.0],
            PRODUCT => [6.0, -3.0],
            _ => [1.5, -3.0],
        };

        assert_eq!(
            input.grad().unwrap().to_vec::<f64>().unwrap(),
            [
                derivative[0],
                derivative[0],
                derivative[0],
                derivative[1],
                derivative[1],
                derivative[1]
            ]
        );
    }
}

#[test]
fn native_f64_reductions_record_only_when_the_input_requests_gradients() {
    let options = ReduceOptions::new([0], false);
    for kind in [MEAN, PRODUCT, SUM] {
        let constant = Tensor::from_slice(&[2.0f64, 4.0]).unwrap();
        assert!(reduce(&constant, kind, &options).track().is_none());
        let tracked = constant.requires_grad(true).unwrap();
        assert!(reduce(&tracked, kind, &options).track().is_some());
        assert!(tracked.grad().is_none());
    }
}

#[test]
fn native_f64_signatures_refuse_wrong_dtype_and_inference_refuses_foreign_device() {
    check_signature::<SUM>();
    check_signature::<MEAN>();
    check_signature::<PRODUCT>();

    let options = ReduceOptions::new([1], false);
    let layout = Layout::from_shape(&[2, 2], 8).unwrap();
    let foreign = (CPU_DEVICE).with_context("foreign");

    for infer in [Mean::infer, Product::infer, SumDims::infer] {
        assert!(
            infer(
                &options,
                &[TensorSpec::new(
                    crate::F64_DTYPE.identity(),
                    &layout,
                    CPU_DEVICE
                )]
            )
            .is_ok()
        );
        assert_eq!(
            infer(
                &options,
                &[TensorSpec::new(
                    crate::F64_DTYPE.identity(),
                    &layout,
                    foreign
                )]
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Device
        );
    }
}

fn check_signature<const KIND: u8>() {
    let options = ReduceOptions::new([1], false);
    let input_layout = Layout::from_shape(&[2, 2], 8).unwrap();
    let output_layout = Layout::from_shape(&[2], 8).unwrap();
    let output = [TensorSpec::new(
        crate::F64_DTYPE.identity(),
        &output_layout,
        CPU_DEVICE,
    )];
    let kernel = super::Native::<KIND>;

    for (dtype, device, expected) in [
        (crate::F64_DTYPE.identity(), CPU_DEVICE, true),
        (crate::F32_DTYPE.identity(), CPU_DEVICE, false),
        (
            crate::F64_DTYPE.identity(),
            (CPU_DEVICE).with_context("foreign"),
            false,
        ),
    ] {
        assert_eq!(
            kernel.supports(
                &options,
                KernelSignature {
                    inputs: &[TensorSpec::new(dtype, &input_layout, device)],
                    outputs: &output,
                    numerics: crate::operation::Numerics::STRICT,
                }
            ),
            expected
        );
    }
}
