pub(super) mod bias;

use crate::dtype::{C64, C128, Complex, Element};
use crate::memory::{AllocationRequest, payload_alignment};
use crate::runtime::{BuiltinCpuProvider, MemoryKind, Runtime};
use crate::{BF16_DTYPE, BackwardOptions, Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor};

fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

#[test]
fn real_float_linear_has_input_weight_and_bias_gradients() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let input = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype)
            .requires_grad(true)
            .unwrap();
        let weight = tensor(&[5.0, 6.0], &[1, 2], dtype)
            .requires_grad(true)
            .unwrap();
        let bias = tensor(&[0.5], &[1], dtype).requires_grad(true).unwrap();

        let output = input.linear(&weight, Some(&bias)).unwrap();

        assert_eq!(output.dtype(), dtype);
        assert_eq!(values(&output), [17.5, 39.5]);

        let seed = tensor(&[2.0, -1.0], &[2, 1], dtype);
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        for (primal, expected) in [
            (&input, &[10.0, 12.0, -5.0, -6.0][..]),
            (&weight, &[-1.0, 0.0][..]),
            (&bias, &[1.0][..]),
        ] {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.dtype(), dtype);
            assert_eq!(values(&gradient), expected);
        }
    }
}

#[test]
fn half_weight_gradient_rounds_after_the_prefix_sum() {
    for (dtype, step) in [
        (&F16_DTYPE, 2.0f64.powi(-10)),
        (&BF16_DTYPE, 2.0f64.powi(-7)),
    ] {
        let input = tensor(&[1.0 + step, -1.0], &[2, 1], dtype);
        let weight = tensor(&[1.0], &[1, 1], dtype).requires_grad(true).unwrap();
        let seed = tensor(&[1.0 + step, 1.0 + 2.0 * step], &[2, 1], dtype);

        input
            .linear(&weight, None)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        let gradient = weight.grad().unwrap();
        assert_eq!(gradient.dtype(), dtype);
        assert_eq!(values(&gradient), [step * step]);
        assert!(input.grad().is_none());
    }
}

#[test]
fn half_bias_fusion_preserves_its_rounding_boundary() {
    for (dtype, step) in [
        (&F16_DTYPE, 2.0f64.powi(-10)),
        (&BF16_DTYPE, 2.0f64.powi(-7)),
    ] {
        let weight = tensor(&[1.0 + step], &[1, 1], dtype);
        let bias = tensor(&[-(1.0 + 2.0 * step)], &[], dtype);
        let matrix = tensor(&[1.0 + step], &[1, 1], dtype);
        let cube = tensor(&[1.0 + step], &[1, 1, 1], dtype);

        assert_eq!(
            values(&matrix.linear(&weight, Some(&bias)).unwrap()),
            [step * step]
        );
        assert_eq!(values(&cube.linear(&weight, Some(&bias)).unwrap()), [0.0]);
    }
}

#[test]
fn empty_contraction_keeps_the_fused_bias_zero_sign() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let matrix = tensor(&[], &[1, 0], dtype);
        let cube = tensor(&[], &[1, 1, 0], dtype);
        let weight = tensor(&[], &[1, 0], dtype);
        let bias = tensor(&[-0.0], &[], dtype);

        assert_eq!(
            values(&matrix.linear(&weight, Some(&bias)).unwrap())[0].to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(
            values(&cube.linear(&weight, Some(&bias)).unwrap())[0].to_bits(),
            0
        );
    }

    complex_empty_contraction::<C64>();
    complex_empty_contraction::<C128>();
    integer_empty_contractions();
}

fn poisoned_output<T: Element>(output: &Tensor) -> Vec<T> {
    let runtime = output.value().runtime();
    let dtype = output.dtype();
    let bytes = output.layout().numel() * dtype.width();
    let alignment = payload_alignment(bytes, dtype.alignment());
    runtime.pool().trim_class(bytes, alignment);
    let mut allocation = runtime
        .pool()
        .checkout(&AllocationRequest {
            bytes,
            alignment,
            device: *runtime.cpu_device().unwrap(),
            kind: MemoryKind::Host,
        })
        .unwrap();
    let pointer = allocation.as_mut_ptr();

    // SAFETY: this exclusive host checkout owns capacity bytes. All-one bits encode
    // NaNs in both complex component widths and nonzero integers in every integer dtype.
    unsafe { pointer.write_bytes(0xff, allocation.capacity()) };
    drop(allocation);

    let observed = output.host_read::<T>().unwrap();
    assert_eq!(
        observed.as_ref().as_ptr().cast::<u8>(),
        pointer.cast_const()
    );
    observed.as_ref().to_vec()
}

fn complex_empty_contraction<C: Complex>() {
    for shape in [&[2, 0][..], &[2, 2, 0][..], &[0][..]] {
        for bias_kind in 0..4 {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                let input = Tensor::from_iter(Vec::<C>::new(), shape).unwrap();
                let weight = Tensor::from_iter(Vec::<C>::new(), &[3, 0]).unwrap();
                let row = [
                    C::from_parts(-0.0, 0.0),
                    C::from_parts(-2.0, 3.0),
                    C::from_parts(0.0, -0.0),
                ];

                let bias = match bias_kind {
                    0 => None,
                    1 => Some(Tensor::from_iter([C::from_parts(-0.0, -0.0)], &[]).unwrap()),
                    2 => Some(Tensor::from_slice(&row).unwrap()),
                    _ => Some(
                        Tensor::from_iter(
                            row.into_iter().flat_map(|value| [C::ZERO, value]),
                            &[3, 2],
                        )
                        .unwrap()
                        .slice(1, crate::SliceRange::new(1, 2))
                        .unwrap()
                        .squeeze(Some(1))
                        .unwrap(),
                    ),
                };

                let output = input.linear(&weight, bias.as_ref()).unwrap();
                let expected_shape = match shape.len() {
                    1 => &[3][..],
                    2 => &[2, 3][..],
                    _ => &[2, 2, 3][..],
                };

                assert_eq!(output.shape(), expected_shape);
                assert_eq!(output.dtype(), C::descriptor());

                let fused = shape.len() == 2 || bias_kind == 2;

                for (index, actual) in poisoned_output::<C>(&output).into_iter().enumerate() {
                    let bias_value = match bias_kind {
                        0 => C::ZERO,
                        1 => C::from_parts(-0.0, -0.0),
                        _ => row[index % 3],
                    };
                    let expected = if fused {
                        bias_value * C::from_parts(1.0, 0.0)
                    } else {
                        C::ZERO + bias_value
                    };
                    let (real, imaginary) = actual.parts();
                    let (expected_real, expected_imaginary) = expected.parts();

                    assert_eq!(real.to_bits(), expected_real.to_bits());
                    assert_eq!(imaginary.to_bits(), expected_imaginary.to_bits());
                }
            });
        }
    }
}

fn integer_empty_contractions() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_iter(Vec::<i32>::new(), &[2, 0]).unwrap();
        let weight = Tensor::from_iter(Vec::<i32>::new(), &[3, 0]).unwrap();
        let bias = Tensor::from_slice(&[1i32, -2, 3]).unwrap();
        let right = Tensor::from_iter(Vec::<i32>::new(), &[0, 3]).unwrap();
        let batch_left = Tensor::from_iter(Vec::<i32>::new(), &[1, 2, 0]).unwrap();
        let batch_right = Tensor::from_iter(Vec::<i32>::new(), &[1, 0, 3]).unwrap();

        for (output, expected) in [
            (input.linear(&weight, None).unwrap(), vec![0; 6]),
            (
                input.linear(&weight, Some(&bias)).unwrap(),
                vec![1, -2, 3, 1, -2, 3],
            ),
            (input.matmul(&right).unwrap(), vec![0; 6]),
            (batch_left.bmm(&batch_right).unwrap(), vec![0; 6]),
        ] {
            assert_eq!(output.layout().numel(), 6);
            assert_eq!(poisoned_output::<i32>(&output), expected);
        }
    });
}

fn complex_seeded_linear<C: Complex>() {
    for mask in [1, 2, 4, 7] {
        let input = Tensor::from_iter(
            [(1.0, 2.0), (3.0, -1.0), (-2.0, 1.0), (1.0, 1.0)]
                .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[2, 2],
        )
        .unwrap()
        .requires_grad(mask & 1 != 0)
        .unwrap();
        let weight = Tensor::from_iter(
            [(2.0, -1.0), (-1.0, 2.0), (1.0, 1.0), (2.0, 0.0)]
                .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[2, 2],
        )
        .unwrap()
        .requires_grad(mask & 2 != 0)
        .unwrap();
        let bias = Tensor::from_iter([C::from_parts(1.0, -1.0), C::from_parts(-2.0, 1.0)], &[2])
            .unwrap()
            .requires_grad(mask & 4 != 0)
            .unwrap();

        let output = input.linear(&weight, Some(&bias)).unwrap();
        assert_eq!(output.dtype(), C::descriptor());
        assert_eq!(output.shape(), &[2, 2]);

        let expected = [(4.0, 9.0), (3.0, 2.0), (-5.0, 4.0), (-3.0, 2.0)];
        assert_eq!(
            output
                .to_vec::<C>()
                .unwrap()
                .into_iter()
                .map(Complex::parts)
                .collect::<Vec<_>>(),
            expected
        );

        let seed = Tensor::from_iter(
            [(1.0, 1.0), (2.0, -1.0), (-1.0, 2.0), (1.0, 0.0)]
                .map(|(real, imaginary)| C::from_parts(real, imaginary)),
            &[2, 2],
        )
        .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        // Integer coordinates make these independently expanded complex polynomials exact
        // in either component width; the adjoints conjugate the primal factors.
        for (ordinal, (primal, expected)) in [
            (
                &input,
                &[(2.0, 0.0), (5.0, -5.0), (-3.0, 2.0), (7.0, 0.0)][..],
            ),
            (
                &weight,
                &[(7.0, -4.0), (3.0, 7.0), (-2.0, -6.0), (8.0, -2.0)][..],
            ),
            (&bias, &[(0.0, 3.0), (3.0, -1.0)][..]),
        ]
        .into_iter()
        .enumerate()
        {
            let gradient = primal.grad();
            assert_eq!(gradient.is_some(), mask & (1 << ordinal) != 0);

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
fn complex_linear_values_and_seeded_vjp_conjugate_each_requested_factor() {
    complex_seeded_linear::<C64>();
    complex_seeded_linear::<C128>();
}

fn complex_empty_shapes<C: Complex>() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let vector = Tensor::from_iter(Vec::<C>::new(), &[0]).unwrap();

        for (shape, expected) in [
            (&[0][..], &[][..]),
            (&[2, 0][..], &[2][..]),
            (&[2, 2, 0][..], &[2, 2][..]),
        ] {
            let input = Tensor::from_iter(Vec::<C>::new(), shape).unwrap();
            let output = input.linear(&vector, None).unwrap();

            assert_eq!(output.shape(), expected);
            assert!(poisoned_output::<C>(&output).into_iter().all(|value| {
                let (real, imaginary) = value.parts();
                real.to_bits() == 0 && imaginary.to_bits() == 0
            }));
        }

        for (shape, weight_shape, expected) in [
            (&[0, 0][..], &[3, 0][..], &[0, 3][..]),
            (&[2, 0][..], &[0, 0][..], &[2, 0][..]),
        ] {
            let input = Tensor::from_iter(Vec::<C>::new(), shape).unwrap();
            let weight = Tensor::from_iter(Vec::<C>::new(), weight_shape).unwrap();
            let output = input.linear(&weight, None).unwrap();

            assert_eq!(output.shape(), expected);
            assert!(output.to_vec::<C>().unwrap().is_empty());
        }

        let input = Tensor::from_iter(Vec::<C>::new(), &[2, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let weight = Tensor::from_iter(Vec::<C>::new(), &[3, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let bias = Tensor::from_iter([C::ZERO; 3], &[3])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.linear(&weight, Some(&bias)).unwrap();

        let seed = Tensor::from_iter(
            [
                C::from_parts(1.0, 2.0),
                C::from_parts(2.0, -1.0),
                C::from_parts(-1.0, 1.0),
                C::from_parts(3.0, -1.0),
                C::from_parts(-1.0, 3.0),
                C::from_parts(2.0, -2.0),
            ],
            &[2, 3],
        )
        .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        for primal in [&input, &weight] {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.shape(), primal.shape());
            assert_eq!(gradient.dtype(), C::descriptor());
            assert!(gradient.to_vec::<C>().unwrap().is_empty());
        }

        let gradient = bias.grad().unwrap();
        assert_eq!(gradient.shape(), &[3]);
        assert_eq!(gradient.dtype(), C::descriptor());
        assert_eq!(
            gradient
                .to_vec::<C>()
                .unwrap()
                .into_iter()
                .map(Complex::parts)
                .collect::<Vec<_>>(),
            [(4.0, 1.0), (1.0, 2.0), (1.0, -1.0)]
        );
    });
}

#[test]
fn complex_linear_empty_contraction_keeps_projected_and_seeded_gradient_shapes() {
    complex_empty_shapes::<C64>();
    complex_empty_shapes::<C128>();
}

#[test]
fn vector_weight_vjp_obeys_each_requested_input_subset() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for mask in 1..8 {
            let input = tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2], dtype)
                .requires_grad(mask & 1 != 0)
                .unwrap();
            let weight = tensor(&[5.0, 6.0], &[2], dtype)
                .requires_grad(mask & 2 != 0)
                .unwrap();
            let bias = tensor(&[0.5], &[], dtype)
                .requires_grad(mask & 4 != 0)
                .unwrap();

            let output = input.linear(&weight, Some(&bias)).unwrap();

            assert_eq!(output.shape(), &[1, 2]);
            assert_eq!(values(&output), [17.5, 39.5]);
            output
                .backward_with(BackwardOptions {
                    seed: Some(tensor(&[2.0, -1.0], &[1, 2], dtype)),
                    ..BackwardOptions::default()
                })
                .unwrap();

            for (ordinal, (primal, expected)) in [
                (&input, &[10.0, 12.0, -5.0, -6.0][..]),
                (&weight, &[-1.0, 0.0][..]),
                (&bias, &[1.0][..]),
            ]
            .into_iter()
            .enumerate()
            {
                let gradient = primal.grad();
                assert_eq!(gradient.is_some(), mask & (1 << ordinal) != 0);

                if let Some(gradient) = gradient {
                    assert_eq!(gradient.dtype(), dtype);
                    assert_eq!(gradient.shape(), primal.shape());
                    assert_eq!(values(&gradient), expected);
                }
            }
        }
    }
}

/// One row keeps the primitive product (and its `-0`); more rows are one contraction over
/// the rows, the ascending fused chain from `+0`, not rounded products summed by the tree.
#[test]
fn other_weight_gradients_keep_single_row_products_and_chain_every_row() {
    for dtype in [&F32_DTYPE, &F64_DTYPE] {
        for rows in [0, 1, 2] {
            // The second fused term keeps the low bits a rounded product would drop: F32
            // publishes `-(step + 2 step²)` where products summed by the tree give `-step`.
            let step = 2.0f64.powi(-23);
            let nan = f64::from_bits(0xfff8_0000_0000_0000);
            let input = tensor(
                &[-0.0, nan, 1.0 + step, -0.0, 0.0, -1.0 - step][..rows * 3],
                &[rows, 3],
                dtype,
            );
            let weight = tensor(&[1.0; 3], &[1, 3], dtype)
                .requires_grad(true)
                .unwrap();
            let seeds = [1.0 + step, 1.0 + 2.0 * step];
            let seed = tensor(&seeds[..rows], &[rows, 1], dtype);

            input
                .linear(&weight, None)
                .unwrap()
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .unwrap();

            let actual: [f64; 3] = values(&weight.grad().unwrap()).try_into().unwrap();
            let is_f32 = dtype == &F32_DTYPE;
            let zero: f64 = if rows == 1 { -0.0 } else { 0.0 };
            let terms = [(1.0 + step, seeds[0]), (-1.0 - step, seeds[1])];
            let chain = if is_f32 {
                let fused = |sum: f32, &(x, y): &(f64, f64)| (x as f32).mul_add(y as f32, sum);
                f64::from(terms[..rows].iter().fold(0.0f32, fused))
            } else {
                let fused = |sum: f64, &(x, y): &(f64, f64)| x.mul_add(y, sum);
                terms[..rows].iter().fold(0.0f64, fused)
            };
            if is_f32 && rows == 2 {
                assert_eq!(chain, -step - 2.0 * step * step);
            }
            let expected = if rows == 0 {
                [0.0; 3]
            } else {
                [zero, nan, chain]
            };

            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }
}
