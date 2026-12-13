//! Complex broadcast and empty norms supplement the existing singleton seeded VJP test.

use crate::dtype::{C64, C128, Complex};
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::operation::{Operation, TensorSpec};
use crate::ops::norm::{Norm, NormOptions};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, Tensor};

#[test]
fn complex_repeated_storage_norm_matches_widened_oracle_and_seeded_vjp() {
    check_repeated::<C64>(2.0e-6);
    check_repeated::<C128>(2.0e-12);
}

fn check_repeated<C: Complex>(tolerance: f64) {
    for keepdim in [false, true] {
        let input = Tensor::from_iter([C::from_parts(3.0, 4.0), C::from_parts(-4.0, 3.0)], &[2, 1])
            .unwrap()
            .expand(&[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = NormOptions::new(2.0, Some(Box::new([1])), keepdim);
        let output = input.norm_dims(&options).unwrap();
        let expected_norm = (3.0f64 * (3.0 * 3.0 + 4.0 * 4.0)).sqrt();

        for value in output
            .cast(&crate::F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
        {
            assert!((value - expected_norm).abs() <= tolerance);
        }

        let shape: &[usize] = if keepdim { &[2, 1] } else { &[2] };
        let seed = Tensor::from_iter([1.25f64, -2.5], shape)
            .unwrap()
            .cast(output.dtype())
            .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), input.dtype());
        assert_eq!(gradient.device(), input.device());
        assert_eq!(gradient.shape(), &[2, 3]);

        for (index, actual) in gradient.to_vec::<C>().unwrap().into_iter().enumerate() {
            let (real, imag, seed) = if index < 3 {
                (3.0, 4.0, 1.25)
            } else {
                (-4.0, 3.0, -2.5)
            };
            let (actual_real, actual_imag) = actual.parts();
            assert!((actual_real - seed * real / expected_norm).abs() <= tolerance);
            assert!((actual_imag - seed * imag / expected_norm).abs() <= tolerance);
        }
    }
}

#[test]
fn complex_empty_norm_has_real_zero_outputs_and_empty_primal_gradients() {
    check_empty::<C64>();
    check_empty::<C128>();
}

fn check_empty<C: Complex>() {
    let input = Tensor::from_iter(std::iter::empty::<C>(), &[2, 0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let options = NormOptions::new(2.0, Some(Box::new([1])), false);
    let output = input.norm_dims(&options).unwrap();

    assert_eq!(output.shape(), &[2]);
    assert_eq!(
        output
            .cast(&crate::F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [0.0, 0.0]
    );

    let seed = Tensor::from_slice(&[1.25f64, -2.5])
        .unwrap()
        .cast(output.dtype())
        .unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.shape(), input.shape());
    assert_eq!(gradient.dtype(), input.dtype());
    assert!(gradient.to_vec::<C>().unwrap().is_empty());
}

#[test]
fn complex_norm_demand_selects_both_primal_saves_only_for_requested_input() {
    let options = NormOptions::new(2.0, None, false);
    let requested = Norm::REQUESTED.unwrap();

    for origin in [SavedOrigin::input(0), SavedOrigin::output(0)] {
        assert_eq!(
            (requested.save)(&options, RequestedInputs::from_ordinals(&[0]), origin),
            SaveKind::Tensor
        );
        assert_eq!(
            (requested.save)(&options, RequestedInputs::from_ordinals(&[]), origin),
            SaveKind::None
        );
    }

    assert!(
        (requested.vjp)(
            &options,
            RequestedVjp::new(RequestedInputs::from_ordinals(&[]), &[], &[])
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn complex_norm_inference_rejects_integer_dtype_and_foreign_device() {
    let layout = Layout::from_shape(&[2, 2], 8).unwrap();
    let options = NormOptions::new(2.0, None, false);

    assert!(
        Norm::infer(
            &options,
            &[TensorSpec::new(
                crate::C64_DTYPE.identity(),
                &layout,
                CPU_DEVICE
            )]
        )
        .is_ok()
    );

    assert_eq!(
        Norm::infer(
            &options,
            &[TensorSpec::new(
                crate::I64_DTYPE.identity(),
                &layout,
                CPU_DEVICE
            )]
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Dtype
    );

    let foreign = (CPU_DEVICE).with_context("foreign");
    assert_eq!(
        Norm::infer(
            &options,
            &[TensorSpec::new(
                crate::C64_DTYPE.identity(),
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
