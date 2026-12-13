use crate::dtype::{C64, C128, Complex};
use crate::operation::{Operation, TensorSpec};
use crate::ops::logaddexp::LogAddExp;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, ErrorKind, Tensor};

fn assert_close<C: Complex>(tensor: &Tensor, expected: &[(f64, f64)]) {
    assert_eq!(tensor.dtype(), C::descriptor());
    let values = tensor.to_vec::<C>().unwrap();
    assert_eq!(values.len(), expected.len());
    let tolerance = if size_of::<C>() == 8 { 3.0e-6 } else { 2.0e-14 };
    for (actual, &(real, imaginary)) in values.into_iter().zip(expected) {
        let (actual_real, actual_imaginary) = actual.parts();
        assert!(
            (actual_real - real).abs() <= tolerance,
            "({actual_real}, {actual_imaginary}) != ({real}, {imaginary})"
        );
        assert!(
            (actual_imaginary - imaginary).abs() <= tolerance,
            "({actual_real}, {actual_imaginary}) != ({real}, {imaginary})"
        );
    }
}

fn broadcast_vjp<C: Complex>() {
    for mask in [1, 2, 3] {
        let left = Tensor::from_iter([C::ZERO; 2], &[2, 1])
            .unwrap()
            .requires_grad(mask & 1 != 0)
            .unwrap();
        let right = Tensor::from_iter(
            [
                C::from_parts(0.0, std::f64::consts::FRAC_PI_2),
                C::from_parts(0.0, -std::f64::consts::FRAC_PI_2),
            ],
            &[1, 2],
        )
        .unwrap()
        .requires_grad(mask & 2 != 0)
        .unwrap();

        let output = left.logaddexp(&right).unwrap();
        assert_eq!(output.shape(), &[2, 2]);

        // exp(±iπ/2)=±i, so the principal logarithm is ln(2)/2 ± iπ/4.
        let real = std::f64::consts::LN_2 * 0.5;
        let imaginary = std::f64::consts::FRAC_PI_4;
        assert_close::<C>(
            &output,
            &[
                (real, imaginary),
                (real, -imaginary),
                (real, imaginary),
                (real, -imaginary),
            ],
        );

        let seed = Tensor::from_iter(
            [(1.0, 2.0), (-2.0, 1.0), (3.0, -1.0), (0.5, -2.0)]
                .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[2, 2],
        )
        .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        // Conjugated weights are (1±i)/2 for left and (1∓i)/2 for right.
        for (primal, requested, expected) in [
            (&left, mask & 1 != 0, &[(-1.0, 3.0), (1.25, -0.25)][..]),
            (&right, mask & 2 != 0, &[(2.5, -1.5), (-0.25, -1.25)][..]),
        ] {
            assert_eq!(primal.grad().is_some(), requested);
            if let Some(gradient) = primal.grad() {
                assert_eq!(gradient.shape(), primal.shape());
                assert_close::<C>(&gradient, expected);
            }
        }
    }
}

#[test]
fn complex_broadcast_values_and_requested_wirtinger_vjps_match_analytic_oracle() {
    broadcast_vjp::<C64>();
    broadcast_vjp::<C128>();
}

#[test]
fn complex_empty_broadcast_preserves_geometry_and_rejects_dtype_device_errors() {
    for dtype in [&crate::C64_DTYPE, &crate::C128_DTYPE] {
        let left = Tensor::zeros_for(&[0, 1], dtype).unwrap();
        let right = Tensor::zeros_for(&[1, 2], dtype).unwrap();

        let output = left.logaddexp(&right).unwrap();
        assert_eq!(output.shape(), &[0, 2]);
        assert_eq!(output.dtype(), dtype);
        assert_eq!(output.numel(), 0);

        let layout = Layout::from_shape(&[2, 1], dtype.width()).unwrap();
        let mut inputs = [TensorSpec::new(dtype.identity(), &layout, CPU_DEVICE); 2];
        assert!(LogAddExp::infer(&(), &inputs).is_ok());

        for ordinal in 0..2 {
            inputs[ordinal].dtype = crate::F64_DTYPE.identity();
            assert_eq!(
                LogAddExp::infer(&(), &inputs).unwrap_err().kind(),
                ErrorKind::Dtype
            );
            inputs[ordinal].dtype = dtype.identity();
            inputs[ordinal].device.context = "foreign-logaddexp";
            assert_eq!(
                LogAddExp::infer(&(), &inputs).unwrap_err().kind(),
                ErrorKind::Device
            );
            inputs[ordinal].device = CPU_DEVICE;
        }
    }
}
