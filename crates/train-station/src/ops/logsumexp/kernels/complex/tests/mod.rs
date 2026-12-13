//! Independent component arithmetic catches conjugation errors on non-real softmax weights.

use crate::dtype::{C64, C128, Complex, DtypeIdentity};
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::operation::{Operation, TensorSpec};
use crate::ops::logsumexp::LogSumExp;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, ReduceOptions, Tensor};

#[test]
fn nonreal_rows_match_widened_values_and_conjugate_wirtinger_vjp() {
    check_rows::<C64>(2.0e-6);
    check_rows::<C128>(2.0e-12);
}

fn check_rows<C: Complex>(tolerance: f64) {
    let values = [(0.25, 0.5), (-0.5, -0.25), (1.0, -0.75), (0.75, 0.375)];
    let seeds = [(0.5, -0.75), (-1.25, 0.25)];
    for keepdim in [false, true] {
        let input = Tensor::from_iter(
            values.map(|(real, imag)| C::from_parts(real, imag)),
            &[2, 2],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let output = input.logsumexp_dim(1, keepdim).unwrap();

        let expected: Vec<_> = values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|row| {
                let real = row
                    .iter()
                    .map(|&(real, imag)| real.exp() * imag.cos())
                    .sum::<f64>();
                let imag = row
                    .iter()
                    .map(|&(real, imag)| real.exp() * imag.sin())
                    .sum::<f64>();
                (real.hypot(imag).ln(), imag.atan2(real))
            })
            .collect();

        for (actual, expected) in output.to_vec::<C>().unwrap().into_iter().zip(&expected) {
            close(actual.parts(), *expected, tolerance);
        }
        let seed_shape: &[usize] = if keepdim { &[2, 1] } else { &[2] };
        output
            .backward_with(BackwardOptions {
                seed: Some(
                    Tensor::from_iter(
                        seeds.map(|(real, imag)| C::from_parts(real, imag)),
                        seed_shape,
                    )
                    .unwrap(),
                ),
                retain: false,
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype(), input.dtype());
        assert_eq!(gradient.shape(), input.shape());
        assert_eq!(gradient.device(), input.device());

        for (index, actual) in gradient.to_vec::<C>().unwrap().into_iter().enumerate() {
            let row = index / 2;
            let magnitude = (values[index].0 - expected[row].0).exp();
            let phase = values[index].1 - expected[row].1;
            let slope = (magnitude * phase.cos(), -magnitude * phase.sin());

            close(
                actual.parts(),
                (
                    seeds[row].0 * slope.0 - seeds[row].1 * slope.1,
                    seeds[row].0 * slope.1 + seeds[row].1 * slope.0,
                ),
                tolerance,
            );
        }
    }
}

fn close(actual: (f64, f64), expected: (f64, f64), tolerance: f64) {
    assert!(
        (actual.0 - expected.0).abs() <= tolerance,
        "{actual:?} != {expected:?}"
    );
    assert!(
        (actual.1 - expected.1).abs() <= tolerance,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn complex_empty_reductions_and_broadcast_inputs_preserve_geometry() {
    check_shapes::<C64>(2.0e-6);
    check_shapes::<C128>(2.0e-12);
}

fn check_shapes<C: Complex>(tolerance: f64) {
    let empty = Tensor::from_iter(std::iter::empty::<C>(), &[2, 0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = empty.logsumexp_dim(1, false).unwrap();
    for value in output.to_vec::<C>().unwrap() {
        assert_eq!(value.parts(), (f64::NEG_INFINITY, 0.0));
    }

    output
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[C::from_parts(0.5, 0.75), C::from_parts(-1.0, 0.25)]).unwrap(),
            ),
            retain: false,
        })
        .unwrap();
    assert_eq!(empty.grad().unwrap().shape(), &[2, 0]);
    assert!(empty.grad().unwrap().to_vec::<C>().unwrap().is_empty());

    let input = Tensor::from_iter(
        [C::from_parts(0.25, 0.5), C::from_parts(-0.5, -0.25)],
        &[2, 1],
    )
    .unwrap()
    .expand(&[2, 3])
    .unwrap()
    .requires_grad(true)
    .unwrap();
    let output = input.logsumexp_dim(1, false).unwrap();

    for (value, (real, imag)) in output
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .zip([(0.25, 0.5), (-0.5, -0.25)])
    {
        close(value.parts(), (real + 3.0f64.ln(), imag), tolerance);
    }

    output
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_slice(&[C::from_parts(1.5, -0.75), C::from_parts(-3.0, 0.375)])
                    .unwrap(),
            ),
            retain: false,
        })
        .unwrap();

    for (index, value) in input
        .grad()
        .unwrap()
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .enumerate()
    {
        close(
            value.parts(),
            if index < 3 {
                (0.5, -0.25)
            } else {
                (-1.0, 0.125)
            },
            tolerance,
        );
    }
}

#[test]
fn no_requested_logsumexp_input_skips_saves_and_vjp() {
    let options = ReduceOptions::new([1], false);
    let requested = LogSumExp::REQUESTED.unwrap();
    let demand = RequestedInputs::from_ordinals(&[]);

    for origin in [SavedOrigin::input(0), SavedOrigin::output(0)] {
        assert_eq!((requested.save)(&options, demand, origin), SaveKind::None);
        assert_eq!(
            (requested.save)(&options, RequestedInputs::from_ordinals(&[0]), origin),
            SaveKind::Tensor
        );
    }

    assert!(
        (requested.vjp)(&options, RequestedVjp::new(demand, &[], &[]))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn logsumexp_inference_rejects_unknown_dtype_and_foreign_device() {
    let layout = Layout::from_shape(&[2, 2], 8).unwrap();
    let options = ReduceOptions::new([1], false);
    let valid = TensorSpec::new(crate::C64_DTYPE.identity(), &layout, CPU_DEVICE);

    assert!(LogSumExp::infer(&options, &[valid]).is_ok());

    let unknown = DtypeIdentity {
        name: "unknown",
        version: "1.0.0",
    };
    assert_eq!(
        LogSumExp::infer(&options, &[TensorSpec::new(unknown, &layout, CPU_DEVICE)])
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Dtype
    );

    let foreign = (CPU_DEVICE).with_context("foreign");
    assert_eq!(
        LogSumExp::infer(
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
