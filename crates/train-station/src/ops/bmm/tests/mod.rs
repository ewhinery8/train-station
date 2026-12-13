use crate::dtype::{C64, C128, Complex};
use crate::kernel::{Kernel, KernelSignature};
use crate::operation::{Numerics, TensorSpec};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BF16_DTYPE, BackwardOptions, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor};
use crate::{C64_DTYPE, C128_DTYPE, SliceRange};

#[test]
fn real_float_batches_keep_their_dtype_in_forward_and_seeded_vjp() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let left = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 1, 2])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter([5.0f64, 6.0, 7.0, 8.0], &[2, 2, 1])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = left.bmm(&right).unwrap();

        assert_eq!(output.dtype(), dtype);
        assert_eq!(output.shape(), &[2, 1, 1]);
        assert_eq!(
            output.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [17.0, 53.0]
        );

        let seed = Tensor::from_iter([2.0f64, -1.0], &[2, 1, 1])
            .unwrap()
            .cast(dtype)
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();
        for (input, expected) in [
            (&left, [10.0, 12.0, -7.0, -8.0]),
            (&right, [2.0, 4.0, -3.0, -4.0]),
        ] {
            let gradient = input.grad().unwrap();
            assert_eq!(gradient.dtype(), dtype);
            assert_eq!(
                gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                expected
            );
        }
    }
}

#[test]
fn wide_batch_views_preserve_offsets_transposes_and_requested_gradients() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for left_requested in [true, false] {
            let left = Tensor::from_iter([99.0f64, 1.0, 3.0, 2.0, 4.0], &[5])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .slice(0, crate::SliceRange::new(1, 5))
                .unwrap()
                .reshape(&[1, 2, 2])
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .requires_grad(left_requested)
                .unwrap();
            let right = Tensor::from_iter([5.0f64, 6.0], &[1, 2, 1])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(!left_requested)
                .unwrap();

            let output = left.bmm(&right).unwrap();

            assert_eq!(output.dtype(), dtype);
            assert_eq!(
                output.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                [17.0, 39.0]
            );

            let seed = Tensor::from_iter([2.0f64, -1.0], &[1, 2, 1])
                .unwrap()
                .cast(dtype)
                .unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..BackwardOptions::default()
                })
                .unwrap();

            let (requested, unrequested, expected) = if left_requested {
                (&left, &right, &[10.0, 12.0, -5.0, -6.0][..])
            } else {
                (&right, &left, &[-1.0, 0.0][..])
            };

            assert!(unrequested.grad().is_none());
            let gradient = requested.grad().unwrap();
            assert_eq!(gradient.dtype(), dtype);
            assert_eq!(gradient.shape(), requested.shape());
            assert_eq!(
                gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                expected
            );
        }
    }
}

#[test]
fn complex_bmm_refuses_an_offset_output_but_admits_a_fresh_output() {
    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        let width = dtype.width();
        let left = Layout::from_shape(&[2, 1, 2], width).unwrap();
        let right = Layout::from_shape(&[2, 2, 1], width).unwrap();
        let inputs = [
            TensorSpec::new(dtype.identity(), &left, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &right, CPU_DEVICE),
        ];

        for offset in [0, width] {
            let output =
                Layout::with_offset_strides(&[2, 1, 1], offset, &[width as isize; 3], width)
                    .unwrap();
            assert!(output.is_contiguous());
            let outputs = [TensorSpec::new(dtype.identity(), &output, CPU_DEVICE)];
            let signature = KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            };

            assert_eq!(
                super::kernels::complex::BmmComplexCpuKernel.supports(&super::Bmm, signature),
                offset == 0
            );
        }
    }
}

fn complex_seeded_batches<C: Complex>() {
    for (track_left, track_right) in [(true, true), (true, false), (false, true)] {
        let left = Tensor::from_iter(
            [
                (99.0, 99.0),
                (1.0, 2.0),
                (3.0, -1.0),
                (-2.0, 1.0),
                (1.0, 1.0),
            ]
            .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[5],
        )
        .unwrap()
        .slice(0, SliceRange::new(1, 5))
        .unwrap()
        .reshape(&[2, 1, 2])
        .unwrap()
        .requires_grad(track_left)
        .unwrap();
        let right = Tensor::from_iter(
            [
                (99.0, 99.0),
                (2.0, -1.0),
                (-1.0, 2.0),
                (1.0, 1.0),
                (2.0, 0.0),
            ]
            .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[5],
        )
        .unwrap()
        .slice(0, SliceRange::new(1, 5))
        .unwrap()
        .reshape(&[2, 2, 1])
        .unwrap()
        .requires_grad(track_right)
        .unwrap();

        assert_eq!(left.layout().byte_offset(), size_of::<C>());
        assert_eq!(right.layout().byte_offset(), size_of::<C>());

        let output = left.bmm(&right).unwrap();

        assert_eq!(output.dtype(), C::descriptor());
        assert_eq!(output.shape(), &[2, 1, 1]);
        assert_eq!(
            output
                .to_vec::<C>()
                .unwrap()
                .into_iter()
                .map(Complex::parts)
                .collect::<Vec<_>>(),
            [(3.0, 10.0), (-1.0, 1.0)]
        );

        let seed = Tensor::from_iter(
            [C::from_parts(1.0, 1.0), C::from_parts(-1.0, 2.0)],
            &[2, 1, 1],
        )
        .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        // Exact coordinate polynomials, with conjugated factors in both adjoints.
        for (primal, tracked, expected) in [
            (
                &left,
                track_left,
                [(1.0, 3.0), (1.0, -3.0), (1.0, 3.0), (-2.0, 4.0)],
            ),
            (
                &right,
                track_right,
                [(3.0, -1.0), (2.0, 4.0), (4.0, -3.0), (1.0, 3.0)],
            ),
        ] {
            let gradient = primal.grad();
            assert_eq!(gradient.is_some(), tracked);

            if let Some(gradient) = gradient {
                assert_eq!(gradient.dtype(), C::descriptor());
                assert_eq!(gradient.shape(), primal.shape());
                assert_eq!(
                    gradient
                        .to_vec::<C>()
                        .unwrap()
                        .into_iter()
                        .map(Complex::parts)
                        .collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }
}

#[test]
fn complex_bmm_offset_inputs_preserve_values_and_seeded_requested_vjps() {
    complex_seeded_batches::<C64>();
    complex_seeded_batches::<C128>();
}
