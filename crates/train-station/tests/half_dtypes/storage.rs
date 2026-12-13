//! Half storage, promotion, arithmetic, reduction, matmul, view, seed and mean behaviour.

use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, ReduceOptions,
    SliceRange, Tensor,
};

use crate::support::{round, tensor, values};
#[test]
fn promotion_storage_and_cast_edges() {
    let half = tensor(&[1.5, -2.0], &[2], &F16_DTYPE)
        .requires_grad(true)
        .unwrap();
    let brain = tensor(&[0.25, 3.0], &[2], &BF16_DTYPE);

    assert_eq!(
        half.add(&brain).unwrap().dtype().identity(),
        F32_DTYPE.identity()
    );
    assert_eq!(
        Tensor::from_slice(&[1u16]).unwrap().dtype().identity().name,
        "u16"
    );

    for dtype in [&F16_DTYPE, &BF16_DTYPE, &F32_DTYPE, &F64_DTYPE] {
        let output = half.cast(dtype).unwrap();
        let seed = tensor(&[-0.25, 1.5], &[2], dtype);
        output
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();
        assert_eq!(
            half.grad().unwrap().dtype().identity(),
            F16_DTYPE.identity()
        );
        assert_eq!(values(&half.grad().unwrap()), [-0.25, 1.5]);
        half.zero_grad().unwrap();
    }

    let integer = half.cast(&train_station::I32_DTYPE).unwrap();
    assert!(integer.retain_grad().is_err());

    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[1.0], &[1], dtype);
        assert_eq!(
            left.add(&Tensor::from_slice(&[1i64]).unwrap())
                .unwrap()
                .dtype()
                .identity(),
            dtype.identity()
        );
    }
}

/// ATen `result_type` (checked against LibTorch 2.14 by the validation probe
/// `rank_zero_result_types_match_libtorch`): a rank-zero operand of a real float does not outrank
/// a dimensioned half, in either operand order. The scalar rounds to the half before the add.
#[test]
fn a_rank_zero_float_does_not_outrank_a_dimensioned_half() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let vector = tensor(&[1.5, -2.0], &[2], dtype);
        for scalar_dtype in [&F32_DTYPE, &F64_DTYPE] {
            let scalar = tensor(&[0.1], &[], scalar_dtype);
            for (left, right) in [(&vector, &scalar), (&scalar, &vector)] {
                let sum = left.add(right).unwrap();
                assert_eq!(sum.dtype().identity(), dtype.identity());
                let rounded = round(0.1, dtype);
                assert_eq!(
                    values(&sum),
                    [round(1.5 + rounded, dtype), round(-2.0 + rounded, dtype)]
                );
            }
        }
    }

    // The other half format is the same category: the dimensioned one wins, in both orders.
    let brain = tensor(&[1.0, 2.0], &[2], &BF16_DTYPE);
    let half_scalar = tensor(&[0.5], &[], &F16_DTYPE);
    assert_eq!(
        brain.mul(&half_scalar).unwrap().dtype().identity(),
        BF16_DTYPE.identity()
    );
    assert_eq!(
        half_scalar.mul(&brain).unwrap().dtype().identity(),
        BF16_DTYPE.identity()
    );

    // A float scalar with a half scalar, and two dimensioned operands, keep the table.
    let f32_scalar = tensor(&[0.5], &[], &F32_DTYPE);
    assert_eq!(
        half_scalar.add(&f32_scalar).unwrap().dtype().identity(),
        F32_DTYPE.identity()
    );
}

#[test]
fn arithmetic_offsets_tails_broadcast_and_seeded_gradients() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let source: Vec<f32> = (0..35).map(|i| (i as f32 - 17.0) * 0.125).collect();
        let left = tensor(&source, &[35], dtype)
            .slice(0, SliceRange::new(1, 34))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[1.25], &[], dtype).requires_grad(true).unwrap();
        let seed = tensor(&[-0.5; 33], &[33], dtype);

        for mode in 0..5 {
            let output = match mode {
                0 => left.add(&right),
                1 => left.sub(&right),
                2 => left.mul(&right),
                3 => left.div(&right),
                _ => left.square(),
            }
            .unwrap();

            let expected: Vec<_> = values(&left)
                .iter()
                .map(|&a| {
                    round(
                        match mode {
                            0 => a + 1.25,
                            1 => a - 1.25,
                            2 => a * 1.25,
                            3 => a / 1.25,
                            _ => a * a,
                        },
                        dtype,
                    )
                })
                .collect();
            assert_eq!(values(&output), expected);

            output
                .backward_with(BackwardOptions::new().with_seed(seed.clone()))
                .unwrap();
            assert_eq!(left.grad().unwrap().dtype().identity(), dtype.identity());

            let expected: Vec<_> = values(&left)
                .iter()
                .map(|&a| {
                    round(
                        match mode {
                            0 | 1 => -0.5,
                            2 => -0.625,
                            3 => -0.5 / 1.25,
                            _ => -a,
                        },
                        dtype,
                    )
                })
                .collect();
            assert_eq!(values(&left.grad().unwrap()), expected);

            left.zero_grad().unwrap();
            right.zero_grad().unwrap();
        }

        let matrix = tensor(&source[..30], &[5, 6], dtype)
            .transpose(0, 1)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let scalar = tensor(&[2.0], &[], dtype).requires_grad(true).unwrap();
        let output = matrix.mul(&scalar).unwrap();
        output
            .backward_with(BackwardOptions::new().with_seed(tensor(&[-0.5; 30], &[6, 5], dtype)))
            .unwrap();
        assert_eq!(values(&matrix.grad().unwrap()), vec![-1.0; 30]);
        assert_eq!(
            values(&scalar.grad().unwrap()),
            [round(-0.5 * source[..30].iter().sum::<f32>(), dtype)]
        );
    }
}

#[test]
fn canonical_reductions_and_declared_gradient_dtypes() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let source: Vec<f32> = (0..4099).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let half = tensor(&source, &[4099], dtype).requires_grad(true).unwrap();
        let wide = half.cast(&F32_DTYPE).unwrap();
        assert_eq!(values(&half.sum().unwrap()), values(&wide.sum().unwrap()));

        let axes = tensor(&source[..4096], &[64, 64], dtype)
            .transpose(0, 1)
            .unwrap();
        assert_eq!(
            values(&axes.sum_dims(&ReduceOptions::new([0], false)).unwrap()),
            values(
                &axes
                    .cast(&F32_DTYPE)
                    .unwrap()
                    .sum_dims(&ReduceOptions::new([0], false))
                    .unwrap()
            )
        );

        half.sum().unwrap().backward().unwrap();
        assert_eq!(values(&half.grad().unwrap()), vec![1.0; 4099]);
        half.zero_grad().unwrap();

        let input = tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype)
            .requires_grad(true)
            .unwrap();
        input.mean().unwrap().backward().unwrap();
        assert_eq!(values(&input.grad().unwrap()), [0.25; 4]);
        input.zero_grad().unwrap();
        input.product().unwrap().backward().unwrap();
        assert_eq!(values(&input.grad().unwrap()), [24.0, 12.0, 8.0, 6.0]);
    }
}

#[test]
fn matmul_keeps_f32_accumulator_across_panels_and_batch_projection() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        for (m, k, n) in [(1, 0, 3), (1, 1, 1), (7, 65, 19), (13, 257, 33)] {
            let a: Vec<_> = (0..m * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.03125)
                .collect();
            let b: Vec<_> = (0..k * n)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
                .collect();

            let left = tensor(&a, &[m, k], dtype);
            let right = tensor(&b, &[k, n], dtype);
            let output = left.matmul(&right).unwrap();
            let expected: Vec<_> = (0..m * n)
                .map(|i| {
                    let mut sum = 0.0f32;
                    for t in 0..k {
                        sum = a[(i / n) * k + t].mul_add(b[t * n + i % n], sum);
                    }
                    round(sum, dtype)
                })
                .collect();
            assert_eq!(values(&output), expected, "{m}/{k}/{n}");
        }

        let left = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0],
            &[2, 3, 2],
            dtype,
        )
        .requires_grad(true)
        .unwrap();
        let output = left.matmul(&right).unwrap();
        assert_eq!(
            values(&output),
            [4.0, 5.0, 10.0, 11.0, 8.0, 10.0, 20.0, 22.0]
        );

        output.sum().unwrap().backward().unwrap();
        assert_eq!(
            values(&left.grad().unwrap()),
            [3.0, 3.0, 6.0, 3.0, 3.0, 6.0]
        );
        assert_eq!(right.grad().unwrap().dtype().identity(), dtype.identity());
    }
}

#[test]
fn mapped_views_and_iterator_gradients_keep_half_bits() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let input = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dtype)
            .requires_grad(true)
            .unwrap();

        input
            .transpose(0, 1)
            .unwrap()
            .contiguous()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(values(&input.grad().unwrap()), [1.0; 6]);
        input.zero_grad().unwrap();

        input
            .slice(1, SliceRange::new(1, 3))
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(
            values(&input.grad().unwrap()),
            [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        );
        input.zero_grad().unwrap();

        let items: Vec<_> = input.iter().collect();
        items[0].add(&items[1]).unwrap().backward().unwrap();
        assert_eq!(
            values(&input.grad().unwrap()),
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        );
    }
}

#[test]
fn nonfinite_seed_classes_signed_zero_and_half_operation_boundaries() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let input = tensor(
            &[
                0.0,
                -0.0,
                1.0,
                -1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ],
            &[7],
            dtype,
        )
        .requires_grad(true)
        .unwrap();
        let seed = tensor(
            &[-1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0],
            &[7],
            dtype,
        );

        input
            .square()
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        let actual = values(&input.grad().unwrap());
        assert_eq!(actual[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(actual[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(actual[2], f32::INFINITY);
        assert_eq!(actual[3], f32::INFINITY);
        assert!(actual[4..].iter().all(|v| v.is_nan()));

        let extreme = if dtype.identity() == F16_DTYPE.identity() {
            65504.0
        } else {
            f32::from_bits(0x7f7f0000)
        };
        let variable = tensor(&[extreme], &[1], dtype).requires_grad(true).unwrap();
        variable
            .square()
            .unwrap()
            .backward_with(
                BackwardOptions::new()
                    .with_seed(tensor(&[0.0], &[1], dtype))
                    .with_retain(false),
            )
            .unwrap();
        assert!(values(&variable.grad().unwrap())[0].is_nan());

        let source = tensor(&[1.0], &[1], dtype);
        let increment = tensor(
            &[if dtype.identity() == F16_DTYPE.identity() {
                0.00048828125
            } else {
                0.00390625
            }],
            &[1],
            dtype,
        );
        let rounded = source.add(&increment).unwrap().add(&increment).unwrap();
        assert_eq!(values(&rounded), [1.0]);
        let big = tensor(&[256.0; 64], &[64], dtype).product().unwrap();
        assert_eq!(values(&big), [f32::INFINITY]);
        let tiny = tensor(&[1.0 / 256.0; 64], &[64], dtype).product().unwrap();
        assert_eq!(values(&tiny), [0.0]);
    }

    assert_eq!(
        Tensor::from_slice(&[65519u128, 65520, 65521, u128::MAX])
            .unwrap()
            .cast(&F16_DTYPE)
            .unwrap()
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|v| v.0)
            .collect::<Vec<_>>(),
        [0x7bff, 0x7c00, 0x7c00, 0x7c00]
    );
    assert_eq!(
        Tensor::from_slice(&[i128::MIN])
            .unwrap()
            .cast(&BF16_DTYPE)
            .unwrap()
            .to_vec::<Bf16>()
            .unwrap(),
        [Bf16(0xff00)]
    );

    let midpoint = (1u128 << 127) + (1u128 << 119);
    let values = Tensor::from_slice(&[midpoint - 1, midpoint, midpoint + 1, u128::MAX])
        .unwrap()
        .cast(&BF16_DTYPE)
        .unwrap()
        .to_vec::<Bf16>()
        .unwrap();
    assert_eq!(
        values,
        [Bf16(0x7f00), Bf16(0x7f00), Bf16(0x7f01), Bf16(0x7f80)]
    );
}

#[test]
fn product_zero_rows_preserve_seed_signs_and_nonfinite_classes() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        for source in [
            [1.125, 0.0, 0.875],
            [-1.0, -0.0, 2.0],
            [0.0, f32::INFINITY, 2.0],
            [f32::NAN, 0.0, 2.0],
            [0.0, 2.0, 0.0],
        ] {
            for seed in [-0.5, -0.0, f32::INFINITY] {
                for all in [false, true] {
                    let input = tensor(&source, &[3], dtype).requires_grad(true).unwrap();
                    let options = if all {
                        ReduceOptions::all()
                    } else {
                        ReduceOptions::new([0], false)
                    };

                    input
                        .product_dims(&options.with_dtype(&F32_DTYPE))
                        .unwrap()
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(Tensor::scalar(seed).unwrap())
                                .with_retain(false),
                        )
                        .unwrap();

                    let actual = values(&input.grad().unwrap());
                    for (index, value) in actual.iter().enumerate() {
                        let slope = source
                            .iter()
                            .enumerate()
                            .filter(|(at, _)| *at != index)
                            .map(|(_, &value)| f64::from(value))
                            .product::<f64>() as f32;
                        let expected =
                            if all && source.iter().filter(|&&value| value == 0.0).count() > 1 {
                                0.0
                            } else {
                                round(seed * slope, dtype)
                            };
                        if expected.is_nan() {
                            assert!(value.is_nan());
                        } else {
                            assert_eq!(
                                value.to_bits(),
                                expected.to_bits(),
                                "{source:?}/{seed}/{all}/{index}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn half_mean_vjp_divides_once_before_half_rounding() {
    for (dtype, count, seed_bits) in [(&F16_DTYPE, 3, 0x406ce7ff), (&BF16_DTYPE, 7, 0x4039f000)] {
        let input = tensor(&vec![1.0; count], &[count], dtype)
            .requires_grad(true)
            .unwrap();
        let seed = f32::from_bits(seed_bits);

        input
            .mean_dims(&ReduceOptions::all().with_dtype(&F32_DTYPE))
            .unwrap()
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::scalar(seed).unwrap())
                    .with_retain(false),
            )
            .unwrap();

        let expected = round(seed / count as f32, dtype).to_bits();
        assert_ne!(
            expected,
            round(seed * ((1.0 / count as f64) as f32), dtype).to_bits()
        );
        assert!(
            values(&input.grad().unwrap())
                .iter()
                .all(|value| value.to_bits() == expected)
        );
    }
}
