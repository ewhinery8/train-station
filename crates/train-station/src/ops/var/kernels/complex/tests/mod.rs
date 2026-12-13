//! Complex moments use exact dyadic inputs and independent component expectations.

use crate::dtype::{C64, C128, Complex};
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::operation::{Operation, TensorSpec};
use crate::ops::{
    std_dev::Std,
    var::{Var, VarOptions},
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, Tensor};

#[test]
fn complex_moments_match_widened_oracle_and_seeded_component_gradients() {
    check_moments::<C64>();
    check_moments::<C128>();
}

fn check_moments<C: Complex>() {
    let values = [(7.0, -6.0), (13.0, 2.0), (-6.0, 6.0), (2.0, 0.0)];
    for take_sqrt in [false, true] {
        for keepdim in [false, true] {
            let input = Tensor::from_iter(
                values.map(|(real, imag)| C::from_parts(real, imag)),
                &[2, 2],
            )
            .unwrap()
            .requires_grad(true)
            .unwrap();
            let options = VarOptions::new([1], keepdim, 0);
            let output = if take_sqrt {
                input.std_dims(&options)
            } else {
                input.var_dims(&options)
            }
            .unwrap();
            let expected = if take_sqrt { 5.0 } else { 25.0 };

            assert_eq!(
                output
                    .cast(&crate::F64_DTYPE)
                    .unwrap()
                    .to_vec::<f64>()
                    .unwrap(),
                [expected, expected]
            );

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
            assert_eq!(gradient.shape(), input.shape());
            assert_eq!(gradient.device(), input.device());

            // Each row has component-centered displacements of modulus five.
            let expected = [(-3.75, -5.0), (3.75, 5.0), (10.0, -7.5), (-10.0, 7.5)];
            for (actual, (real, imag)) in gradient.to_vec::<C>().unwrap().into_iter().zip(expected)
            {
                let divisor = if take_sqrt { 10.0 } else { 1.0 };
                let expected = C::from_parts(real / divisor, imag / divisor).parts();
                assert_eq!(actual.parts(), expected);
            }
        }
    }
}

#[test]
fn complex_moments_handle_empty_domains_and_repeated_storage() {
    check_shapes::<C64>();
    check_shapes::<C128>();
}

fn check_shapes<C: Complex>() {
    for take_sqrt in [false, true] {
        let empty = Tensor::from_iter(std::iter::empty::<C>(), &[2, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = VarOptions::new([1], false, 0);
        let output = if take_sqrt {
            empty.std_dims(&options)
        } else {
            empty.var_dims(&options)
        }
        .unwrap();

        assert!(
            output
                .cast(&crate::F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap()
                .iter()
                .all(|value| value.is_nan())
        );

        let seed = Tensor::from_slice(&[0.5f64, -1.25])
            .unwrap()
            .cast(output.dtype())
            .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert_eq!(empty.grad().unwrap().shape(), &[2, 0]);
        assert!(empty.grad().unwrap().to_vec::<C>().unwrap().is_empty());

        let expanded =
            Tensor::from_iter([C::from_parts(3.0, 4.0), C::from_parts(-4.0, 3.0)], &[2, 1])
                .unwrap()
                .expand(&[2, 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
        let output = if take_sqrt {
            expanded.std_dims(&options)
        } else {
            expanded.var_dims(&options)
        }
        .unwrap();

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

        assert!(
            expanded
                .grad()
                .unwrap()
                .to_vec::<C>()
                .unwrap()
                .into_iter()
                .all(|value| value.parts() == (0.0, 0.0))
        );
    }
}

#[test]
fn no_requested_moment_input_skips_saves_and_vjp() {
    let options = VarOptions::new([1], false, 0);
    let demand = RequestedInputs::from_ordinals(&[]);

    for (take_sqrt, requested) in [
        (false, Var::REQUESTED.unwrap()),
        (true, Std::REQUESTED.unwrap()),
    ] {
        for origin in [SavedOrigin::input(0), SavedOrigin::output(0)] {
            assert_eq!((requested.save)(&options, demand, origin), SaveKind::None);
            assert_eq!(
                (requested.save)(&options, RequestedInputs::from_ordinals(&[0]), origin),
                if origin == SavedOrigin::input(0) || take_sqrt {
                    SaveKind::Tensor
                } else {
                    SaveKind::None
                }
            );
        }
        assert!(
            (requested.vjp)(&options, RequestedVjp::new(demand, &[], &[]))
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn complex_moment_inference_rejects_integer_dtype_and_foreign_device() {
    let layout = Layout::from_shape(&[2, 2], 8).unwrap();
    let options = VarOptions::new([1], false, 0);

    for infer in [Var::infer, Std::infer] {
        assert!(
            infer(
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
            infer(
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
            infer(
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
}
