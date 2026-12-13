use crate::dtype::{C64, C128, Complex};
use crate::{
    BF16_DTYPE, BackwardOptions, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor,
};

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
fn broadcast_bias_shapes_have_seeded_input_weight_and_bias_vjps() {
    let cases: &[(&[usize], &[f64])] = &[
        (&[], &[21.0]),
        (&[1], &[21.0]),
        (&[3], &[5.0, 7.0, 9.0]),
        (&[1, 1], &[21.0]),
        (&[2, 1], &[6.0, 15.0]),
        (&[1, 3], &[5.0, 7.0, 9.0]),
        (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ];

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for &(shape, bias_gradient) in cases {
            for demand in [1, 2, 4, 7] {
                let input = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype)
                    .requires_grad(demand & 1 != 0)
                    .unwrap();
                let weight = tensor(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2], dtype)
                    .requires_grad(demand & 2 != 0)
                    .unwrap();
                let bias = tensor(&vec![10.0; bias_gradient.len()], shape, dtype)
                    .requires_grad(demand & 4 != 0)
                    .unwrap();

                let output = input.linear(&weight, Some(&bias)).unwrap();

                assert_eq!(output.shape(), &[2, 3]);
                assert_eq!(values(&output), [11.0, 12.0, 13.0, 13.0, 14.0, 17.0]);

                output
                    .backward_with(BackwardOptions {
                        seed: Some(tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dtype)),
                        ..BackwardOptions::default()
                    })
                    .unwrap();

                for (ordinal, (primal, expected)) in [
                    (&input, &[4.0, 5.0, 10.0, 11.0][..]),
                    (&weight, &[13.0, 18.0, 17.0, 24.0, 21.0, 30.0][..]),
                    (&bias, bias_gradient),
                ]
                .into_iter()
                .enumerate()
                {
                    let gradient = primal.grad();
                    assert_eq!(gradient.is_some(), demand & (1 << ordinal) != 0);
                    if let Some(gradient) = gradient {
                        assert_eq!(gradient.shape(), primal.shape());
                        assert_eq!(gradient.dtype(), dtype);
                        assert_eq!(values(&gradient), expected);
                    }
                }
            }
        }
    }
}

#[test]
fn bias_admission_follows_the_fused_flattened_matrix_and_unfused_output() {
    let input = Tensor::zeros(&[2, 3, 2]).unwrap();
    let weight = Tensor::zeros(&[4, 2]).unwrap();

    // ATen flattens the input to [6,2] before addmm: [6,1] is accepted even
    // though it cannot broadcast to [2,3,4], while [1,1,4] is refused.
    let bias = Tensor::from_iter((1..=6).map(|value| value as f32), &[6, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = input.linear(&weight, Some(&bias)).unwrap();

    assert_eq!(output.shape(), &[2, 3, 4]);
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        (1..=6)
            .flat_map(|value| [value as f32; 4])
            .collect::<Vec<_>>()
    );

    output
        .backward_with(BackwardOptions {
            seed: Some(
                Tensor::from_iter([1.0f32; 24], &[4, 3, 2])
                    .unwrap()
                    .transpose(0, 2)
                    .unwrap(),
            ),
            ..BackwardOptions::default()
        })
        .unwrap();

    assert_eq!(bias.grad().unwrap().shape(), &[6, 1]);
    assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), [4.0; 6]);

    let higher_rank_bias = Tensor::zeros(&[1, 1, 4]).unwrap();
    assert_eq!(
        input
            .linear(&weight, Some(&higher_rank_bias))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );

    let moved = Tensor::zeros(&[3, 2, 2]).unwrap().transpose(0, 1).unwrap();
    assert_eq!(
        moved
            .linear(&weight, Some(&higher_rank_bias))
            .unwrap()
            .shape(),
        &[2, 3, 4]
    );

    let output_expanding_bias = Tensor::zeros(&[2, 1, 3, 4]).unwrap();
    assert_eq!(
        moved
            .linear(&weight, Some(&output_expanding_bias))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );

    let vector = Tensor::zeros(&[2]).unwrap();
    let scalar = Tensor::scalar(0.0f32).unwrap();
    assert_eq!(
        Tensor::zeros(&[3, 2])
            .unwrap()
            .linear(&vector, Some(&scalar))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );
    assert!(input.linear(&vector, Some(&scalar)).is_ok());
}

#[test]
fn strided_bias_and_empty_outputs_preserve_forward_and_bias_gradient_shapes() {
    let input = Tensor::zeros(&[2, 2, 1]).unwrap();
    let weight = Tensor::zeros(&[3, 1]).unwrap();
    let bias = Tensor::from_iter((1..=12).map(|value| value as f32), &[2, 3, 2])
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input.linear(&weight, Some(&bias)).unwrap();
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        bias.to_vec::<f32>().unwrap()
    );

    output.sum().unwrap().backward().unwrap();
    assert_eq!(bias.grad().unwrap().shape(), bias.shape());
    assert_eq!(bias.grad().unwrap().to_vec::<f32>().unwrap(), [1.0; 12]);

    for (shape, bias_shape) in [(&[0, 2][..], &[1, 3][..]), (&[2, 2][..], &[2, 0][..])] {
        let input = Tensor::zeros(shape).unwrap().requires_grad(true).unwrap();
        let columns = *bias_shape.last().unwrap();
        let weight = Tensor::zeros(&[columns, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let bias = Tensor::zeros(bias_shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.linear(&weight, Some(&bias)).unwrap();
        assert!(output.to_vec::<f32>().unwrap().is_empty());
        output.sum().unwrap().backward().unwrap();

        for primal in [&input, &weight, &bias] {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.shape(), primal.shape());
            assert!(
                gradient
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|&value| value == 0.0)
            );
        }
    }
}

#[test]
fn broadcast_half_bias_preserves_fused_rounding_and_empty_contraction_zero_signs() {
    for (dtype, step) in [
        (&F16_DTYPE, 2.0f64.powi(-10)),
        (&BF16_DTYPE, 2.0f64.powi(-7)),
    ] {
        let input = tensor(&[1.0 + step; 2], &[2, 1], dtype);
        let weight = tensor(&[1.0 + step], &[1, 1], dtype);
        let bias = tensor(&[-(1.0 + 2.0 * step); 2], &[2, 1], dtype);

        assert_eq!(
            values(&input.linear(&weight, Some(&bias)).unwrap()),
            [step * step; 2]
        );

        let input = tensor(&[1.0 + step; 4], &[2, 2, 1], dtype);
        let bias = tensor(&[-(1.0 + 2.0 * step); 4], &[2, 2, 1], dtype);

        assert_eq!(
            values(&input.linear(&weight, Some(&bias)).unwrap()),
            [0.0; 4]
        );

        let input = tensor(&[], &[2, 0], dtype);
        let weight = tensor(&[], &[3, 0], dtype);
        let bias = tensor(&[-0.0; 2], &[2, 1], dtype);

        assert!(
            values(&input.linear(&weight, Some(&bias)).unwrap())
                .iter()
                .all(|value| value.to_bits() == (-0.0f64).to_bits())
        );
    }
}

fn complex_bias<C: Complex>() {
    let input = Tensor::from_iter([C::from_parts(1.0, 0.0); 4], &[2, 2]).unwrap();
    let weight = Tensor::from_iter([C::from_parts(1.0, 0.0); 6], &[3, 2]).unwrap();
    let bias = Tensor::from_iter([C::from_parts(10.0, 1.0); 2], &[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input.linear(&weight, Some(&bias)).unwrap();

    assert_eq!(
        output
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .map(Complex::parts)
            .collect::<Vec<_>>(),
        [(12.0, 1.0); 6]
    );

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter([C::from_parts(1.0, 2.0); 6], &[2, 3]).unwrap()),
            ..BackwardOptions::default()
        })
        .unwrap();

    assert_eq!(
        bias.grad()
            .unwrap()
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .map(Complex::parts)
            .collect::<Vec<_>>(),
        [(3.0, 6.0); 2]
    );

    let empty = Tensor::from_iter(Vec::<C>::new(), &[2, 0]).unwrap();
    let weight = Tensor::from_iter(Vec::<C>::new(), &[3, 0]).unwrap();
    assert_eq!(
        empty
            .linear(&weight, Some(&bias))
            .unwrap()
            .to_vec::<C>()
            .unwrap()
            .into_iter()
            .map(Complex::parts)
            .collect::<Vec<_>>(),
        [(10.0, 1.0); 6]
    );
}

#[test]
fn complex_broadcast_bias_has_seeded_vjp_and_initializes_empty_contractions() {
    complex_bias::<C64>();
    complex_bias::<C128>();
}

#[test]
fn integer_broadcast_bias_uses_every_supported_wrapping_width() {
    for dtype in [
        &crate::I8_DTYPE,
        &crate::U8_DTYPE,
        &crate::I16_DTYPE,
        &crate::U16_DTYPE,
        &crate::I32_DTYPE,
        &crate::U32_DTYPE,
        &crate::I64_DTYPE,
        &crate::U64_DTYPE,
        &crate::I128_DTYPE,
        &crate::U128_DTYPE,
    ] {
        let input = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype);
        let weight = tensor(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2], dtype);
        let bias = tensor(&[10.0, 20.0], &[2, 1], dtype);

        assert_eq!(
            values(&input.linear(&weight, Some(&bias)).unwrap()),
            [11.0, 12.0, 13.0, 23.0, 24.0, 27.0]
        );

        let empty = tensor(&[], &[2, 0], dtype);
        let weight = tensor(&[], &[3, 0], dtype);
        assert_eq!(
            values(&empty.linear(&weight, Some(&bias)).unwrap()),
            [10.0, 10.0, 10.0, 20.0, 20.0, 20.0]
        );
    }

    let input = Tensor::from_iter([u128::MAX; 2], &[2, 1]).unwrap();
    let weight = Tensor::from_iter([2u128], &[1, 1]).unwrap();
    let bias = Tensor::from_iter([u128::MAX; 2], &[2, 1]).unwrap();

    assert_eq!(
        input
            .linear(&weight, Some(&bias))
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [u128::MAX - 2; 2]
    );
}

#[test]
fn integer_broadcast_bias_stays_serial_while_simple_bias_keeps_forced_teams() {
    use crate::I32_DTYPE;
    use crate::kernel::{ConfigurationQuery, Kernel, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;
    use crate::tensor::Layout;

    let input = Layout::from_shape(&[2, 33], 4).unwrap();
    let weight = Layout::from_shape(&[17, 33], 4).unwrap();
    let output = Layout::from_shape(&[2, 17], 4).unwrap();
    let attributes = super::super::Linear::new(false, Some(false));
    let kernel = crate::ops::linear::kernels::int::LinearIntCpuKernel;

    for (shape, simple) in [(&[17][..], true), (&[2, 1][..], false)] {
        let bias = Layout::from_shape(shape, 4).unwrap();
        let inputs = [
            TensorSpec::new(I32_DTYPE.identity(), &input, CPU_DEVICE),
            TensorSpec::new(I32_DTYPE.identity(), &weight, CPU_DEVICE),
            TensorSpec::new(I32_DTYPE.identity(), &bias, CPU_DEVICE),
        ];
        let outputs = [TensorSpec::new(I32_DTYPE.identity(), &output, CPU_DEVICE)];
        let signature = KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: Numerics::STRICT,
        };

        assert!(kernel.supports(&attributes, signature));

        for limit in [1, 2, 4] {
            let configurations =
                kernel.configurations(&attributes, ConfigurationQuery::new(signature, None, limit));
            let serial = configurations.as_slice()[0];

            assert_eq!(serial.workers(), 1);
            assert_eq!(serial.identity().name(), "serial-scalar-cleanup");
            assert!(!serial.force_only());
            assert_eq!(
                configurations.len(),
                if simple && cfg!(feature = "parallel") {
                    1 + usize::from(limit >= 2) + usize::from(limit >= 4)
                } else {
                    1
                }
            );

            for configuration in &configurations.as_slice()[1..] {
                assert!(configuration.force_only());
                assert!(configuration.workers() <= limit);
            }
        }
    }
}

/// Candidate schedules of an F32 `linear` of `rows` inputs of 512 terms into `features` on
/// AVX2, with an adjacent bias when `biased`.
fn candidates(rows: usize, features: usize, biased: bool) -> crate::kernel::ConfigurationSet {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::layout::Layout;
    use crate::operation::{Numerics, TensorSpec};

    let input = Layout::from_shape(&[rows, 512], 4).unwrap();
    let weight = Layout::from_shape(&[features, 512], 4).unwrap();
    let bias = Layout::from_shape(&[features], 4).unwrap();
    let output = Layout::from_shape(&[rows, features], 4).unwrap();
    let spec = |layout| TensorSpec::new(F32_DTYPE.identity(), layout, crate::runtime::CPU_DEVICE);
    let inputs = [spec(&input), spec(&weight), spec(&bias)];
    let outputs = [spec(&output)];
    let signature = KernelSignature {
        inputs: &inputs[..if biased { 3 } else { 2 }],
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    super::super::linear_configs(ConfigurationQuery::new(signature, None, 4), IsaLane::Avx2)
}

#[test]
fn a_transposed_product_declares_the_scratch_matrix_its_kernel_checks_out() {
    use crate::ops::matmul::{Facts, Projection};

    // 128 inputs into 1536 features run as `W Xᵀ` into a scratch matrix of one element
    // for each output. Every schedule declares it beside the packs of that product, and
    // the kernel checks out the bytes of the same rule.
    let matrix = 128 * 1536 * 4;
    let facts = Facts {
        one: true,
        rows: 128,
        columns: 1536,
        k: 512,
        element: 4,
        input_term: 4,
        weight: (2048, 4),
        bias: Some(4),
        whole: true,
    };
    assert_eq!(Projection::of(&facts), Projection::Transposed);
    assert_eq!(Projection::Transposed.scratch_bytes(&facts), matrix);
    // A bias whose elements are not adjacent is laid out in a row behind the matrix.
    let apart = Facts {
        bias: Some(0),
        ..facts
    };
    assert_eq!(
        Projection::Transposed.scratch_bytes(&apart),
        matrix + 1536 * 4
    );

    for biased in [false, true] {
        let set = candidates(128, 1536, biased);
        assert!(!set.is_empty());
        for schedule in set.as_slice() {
            let declared = schedule.resources().scratch_bytes();
            let name = schedule.identity().name();
            assert!(declared >= matrix as u64, "{name} declares {declared}");
            assert_eq!(declared % 64, 0, "{name}");
        }
    }

    // Products that run where the output lies hold nothing beside their packs: one row is
    // the tree and four rows read across the weight, neither with a pack.
    for rows in [1, 4] {
        assert_eq!(Projection::Rows.scratch_bytes(&facts), 0);
        assert_eq!(Projection::Vector.scratch_bytes(&facts), 0);
        let serial = candidates(rows, 1536, true).as_slice()[0];
        assert_eq!(serial.resources().scratch_bytes(), 0, "{rows} rows");
    }
}
