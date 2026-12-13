//! Functional half fmod extents, requested gradients and observed serial kernel configurations.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, BuiltinCpuProvider, Dtype, ErrorKind, F16, F16_DTYPE,
    Runtime, Tensor,
};

const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];
const LEFT: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

fn half(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    if tensor.dtype().identity() == F16_DTYPE.identity() {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.to_f32())
            .collect()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .iter()
            .map(|value| value.to_f32())
            .collect()
    }
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    values(tensor)
        .iter()
        .map(|value| {
            if value.is_nan() {
                f32::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

fn assert_values(actual: &Tensor, expected: &[f32]) {
    assert_eq!(
        bits(actual),
        bits(&half(expected, actual.shape(), actual.dtype()))
    );
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(half(seed, output.shape(), output.dtype()))
                .with_retain(false),
        )
        .unwrap();
}

fn source_index(mut position: usize, shape: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;

    for (&result, &operand) in RESULT.iter().zip(shape).rev() {
        let coordinate = position % result;
        position /= result;
        if operand != 1 {
            index += coordinate * stride;
        }
        stride *= operand;
    }

    index
}

#[test]
fn rank_nine_unbroadcasts_both_requested_gradients() {
    for dtype in HALVES {
        let left: Vec<_> = (0..12).map(|index| index as f32 - 5.5).collect();
        let right: Vec<_> = (0..12).map(|index| [2.0, -2.0, 4.0][index % 3]).collect();
        let seed: Vec<_> = (0..72)
            .map(|index| [1.5, -2.0, 0.5, -0.25][index % 4])
            .collect();
        let mut first_gradient = vec![0.0; 12];
        let mut second_gradient = vec![0.0; 12];
        let expected: Vec<_> = seed
            .iter()
            .enumerate()
            .map(|(position, &seed)| {
                let first = source_index(position, &LEFT);
                let second = source_index(position, &RIGHT);
                first_gradient[first] += seed;
                second_gradient[second] += -seed * (left[first] / right[second]).trunc();
                left[first] % right[second]
            })
            .collect();

        for demand in 1..=3 {
            let dividend = half(&left, &LEFT, dtype)
                .requires_grad(demand & 1 != 0)
                .unwrap();
            let divisor = half(&right, &RIGHT, dtype)
                .requires_grad(demand & 2 != 0)
                .unwrap();
            let output = dividend.fmod(&divisor).unwrap();

            assert_eq!(output.shape(), RESULT);
            assert_values(&output, &expected);
            backward(&output, &seed);

            for (slot, (operand, expected)) in
                [(&dividend, &first_gradient), (&divisor, &second_gradient)]
                    .into_iter()
                    .enumerate()
            {
                if demand & (1 << slot) == 0 {
                    assert!(operand.grad().is_none());
                    continue;
                }

                let gradient = operand.grad().unwrap();
                assert_eq!(gradient.shape(), operand.shape());
                assert_eq!(gradient.dtype().identity(), dtype.identity());
                assert_values(&gradient, expected);
            }
        }
    }
}

#[test]
fn four_empty_forms_publish_typed_zero_gradients_at_each_demand() {
    let shapes: [(&[usize], &[usize], &[usize]); 4] = [
        (&[0], &[1], &[0]),
        (&[2, 0], &[2, 1], &[2, 0]),
        (&[0, 3], &[1, 3], &[0, 3]),
        (&[], &[0, 2], &[0, 2]),
    ];

    for dtype in HALVES {
        for (left, right, result) in shapes {
            for demand in 1..=3 {
                let dividend = half(&vec![7.5; left.iter().product()], left, dtype)
                    .requires_grad(demand & 1 != 0)
                    .unwrap();
                let divisor = half(&vec![2.0; right.iter().product()], right, dtype)
                    .requires_grad(demand & 2 != 0)
                    .unwrap();
                let output = dividend.fmod(&divisor).unwrap();
                assert_eq!(output.shape(), result);
                assert_values(&output, &[]);
                backward(&output, &[]);

                for (slot, operand) in [&dividend, &divisor].into_iter().enumerate() {
                    if demand & (1 << slot) == 0 {
                        assert!(operand.grad().is_none());
                        continue;
                    }

                    let gradient = operand.grad().unwrap();
                    assert_eq!(gradient.shape(), operand.shape());
                    assert_eq!(gradient.dtype().identity(), dtype.identity());
                    assert_values(&gradient, &vec![0.0; operand.shape().iter().product()]);
                }
            }
        }
    }
}

#[test]
fn invalid_broadcast_refuses_before_evaluation_and_recovers() {
    for dtype in HALVES {
        let dividend = half(&[1.0, 2.0], &[2], dtype).requires_grad(true).unwrap();
        let divisor = half(&[1.0, 2.0, 0.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();

        for left in [&dividend, &half(&[], &[0], dtype)] {
            assert_eq!(left.fmod(&divisor).err().unwrap().kind(), ErrorKind::Shape);
        }
        assert!(dividend.grad().is_none() && divisor.grad().is_none());

        assert_values(
            &dividend.fmod(&half(&[1.5], &[], dtype)).unwrap(),
            &[1.0, 0.5],
        );
    }
}

#[test]
fn literal_ieee_ties_and_largest_finite_keep_signed_remainders() {
    for dtype in HALVES {
        let brain = dtype.identity() == BF16_DTYPE.identity();
        let (largest, tiny) = if brain {
            (Bf16(0x7f7f).to_f32(), Bf16(1).to_f32())
        } else {
            (F16(0x7bff).to_f32(), F16(1).to_f32())
        };
        let inf = f32::INFINITY;
        let nan = f32::NAN;

        let left = [
            7.5, -7.5, 6.0, -6.0, largest, -largest, tiny, -tiny, 1.0, -1.0, 0.0, -0.0, inf, nan,
        ];
        let right = [
            -2.0, 2.0, 3.0, 3.0, tiny, tiny, 2.0, 2.0, inf, -inf, 0.0, -0.0, 2.0, 1.0,
        ];

        assert_values(
            &half(&left, &[14], dtype)
                .fmod(&half(&right, &[14], dtype))
                .unwrap(),
            &[
                1.5, -1.5, 0.0, -0.0, 0.0, -0.0, tiny, -tiny, 1.0, -1.0, nan, nan, nan, nan,
            ],
        );
    }
}

#[test]
fn signed_special_and_saturating_seeds_cover_every_demand() {
    for dtype in HALVES {
        let max = if dtype.identity() == F16_DTYPE.identity() {
            F16(0x7bff).to_f32()
        } else {
            Bf16(0x7f7f).to_f32()
        };

        for seed in [
            vec![1.5, -2.0, 0.5, -0.25],
            vec![0.0, -0.0, f32::NAN, f32::INFINITY],
            vec![max, -max, max, -max],
        ] {
            for demand in 1..=3 {
                let dividend = half(&[7.5, -7.5, 6.0, -6.0], &[4], dtype)
                    .requires_grad(demand & 1 != 0)
                    .unwrap();
                let divisor = half(&[2.0; 4], &[4], dtype)
                    .requires_grad(demand & 2 != 0)
                    .unwrap();
                backward(&dividend.fmod(&divisor).unwrap(), &seed);

                for (slot, operand) in [&dividend, &divisor].into_iter().enumerate() {
                    if demand & (1 << slot) == 0 {
                        assert!(operand.grad().is_none());
                        continue;
                    }

                    let expected = if slot == 0 {
                        seed.clone()
                    } else {
                        seed.iter()
                            .zip([3.0, -3.0, 3.0, -3.0])
                            .map(|(&seed, quotient)| -seed * quotient)
                            .collect()
                    };

                    let gradient = operand.grad().unwrap();
                    assert_eq!(gradient.shape(), operand.shape());
                    assert_eq!(gradient.dtype().identity(), dtype.identity());
                    assert_values(&gradient, &expected);
                }
            }
        }
    }
}

#[test]
fn repeated_and_shared_leaves_accumulate_and_scalar_gradients_reduce() {
    for dtype in HALVES {
        let leaf = half(&[1.5, -2.0, 0.5, -0.25], &[4], dtype)
            .requires_grad(true)
            .unwrap();
        let output = leaf.fmod(&leaf).unwrap();
        assert_values(&output, &[0.0, -0.0, 0.0, -0.0]);
        backward(&output, &[1.5, -2.0, 0.5, -0.25]);
        assert_values(&leaf.grad().unwrap(), &[0.0; 4]);
        leaf.zero_grad().unwrap();

        let shared = leaf
            .fmod(&half(&[2.0], &[], dtype))
            .unwrap()
            .add(&leaf.fmod(&half(&[3.0], &[], dtype)).unwrap())
            .unwrap();
        backward(&shared, &[1.5, -2.0, 0.5, -0.25]);
        assert_values(&leaf.grad().unwrap(), &[3.0, -4.0, 1.0, -0.5]);

        let divisor = half(&[2.0], &[], dtype).requires_grad(true).unwrap();
        let dividend = half(&[7.5, -7.5], &[2], dtype).requires_grad(true).unwrap();
        backward(&dividend.fmod(&divisor).unwrap(), &[1.5, -2.0]);
        assert_eq!(divisor.grad().unwrap().shape(), []);
        assert_values(&divisor.grad().unwrap(), &[-10.5]);
    }
}

#[test]
fn eligible_forced_kernels_are_observed_with_identical_bits_at_one_and_four_worker_limits() {
    let features = CpuFeatures::detect();
    let mut kernels = vec![("fmod_cpu_scalar", "1.0.0")];

    if features.sse2() {
        kernels.push(("fmod_cpu_sse", "1.0.0"));
    }
    if features.avx2() && features.fma() {
        kernels.push(("fmod_cpu_avx2", "1.0.0"));
    }
    if features.avx512f() && features.fma() {
        kernels.push(("fmod_cpu_avx512", "1.0.0"));
    }

    for dtype in HALVES {
        let mut baseline = None;
        for (kernel, version) in &kernels {
            for workers in [1, 4] {
                let runtime = Runtime::builder()
                    .cpu_features(train_station::runtime::CpuFeatures::ALL)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(32)
                    .dispatch_mode(DispatchMode::force(*kernel, *version))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    let count = 65_553;
                    let left: Vec<_> = (0..count).map(|index| (index % 31) as f32 - 15.5).collect();
                    let right: Vec<_> = (0..count)
                        .map(|index| [2.0, -2.0, 4.0][index % 3])
                        .collect();

                    let dividend = half(&left, &[count], dtype).requires_grad(true).unwrap();
                    let divisor = half(&right, &[count], dtype).requires_grad(true).unwrap();
                    let output = dividend.fmod(&divisor).unwrap();
                    let expected: Vec<_> = left
                        .iter()
                        .zip(&right)
                        .map(|(&left, &right)| left % right)
                        .collect();

                    assert_values(&output, &expected);

                    let paths: Vec<_> = runtime
                        .selected_paths()
                        .into_iter()
                        .filter(|path| path.name.starts_with("fmod_cpu_"))
                        .collect();
                    assert_eq!(paths.len(), 1, "{paths:?}");
                    assert_eq!(paths[0].name, *kernel);
                    assert_eq!(
                        paths[0].workers(),
                        1,
                        "half execution stays serial at either limit"
                    );

                    let mut observed = bits(&output);
                    backward(&output, &vec![0.5; count]);
                    observed.extend(bits(&dividend.grad().unwrap()));
                    observed.extend(bits(&divisor.grad().unwrap()));

                    if let Some(baseline) = &baseline {
                        assert_eq!(&observed, baseline);
                    } else {
                        baseline = Some(observed);
                    }
                });
            }
        }
    }
}

#[test]
fn original_wider_scalar_divisors_keep_their_values_for_every_seed_and_demand() {
    for dtype in HALVES {
        for wide in [false, true] {
            let brain = dtype.identity() == BF16_DTYPE.identity();

            let (left, divisor) = match (brain, wide) {
                (false, false) => (102.375, 0.1),
                (true, false) => (1.0, 0.1),
                (false, true) => (7.0, 0.7),
                (true, true) => (89.5, 0.7),
            };

            let narrow = values(&half(&[divisor as f32], &[], dtype))[0];
            let original_quotient = (left / divisor as f32).trunc();
            let narrowed_quotient = (left / narrow).trunc();
            assert_ne!(original_quotient, narrowed_quotient);

            let quotient = values(&half(&[original_quotient], &[1], dtype))[0];
            let maximum = if brain {
                Bf16(0x7f7f).to_f32()
            } else {
                F16(0x7bff).to_f32()
            };

            for seed in [1.5, -2.0, 0.0, -0.0, f32::NAN, f32::INFINITY, -maximum] {
                for demand in 1..=3 {
                    let dividend = half(&[left], &[1], dtype)
                        .requires_grad(demand & 1 != 0)
                        .unwrap();
                    let divisor = if wide {
                        Tensor::from_slice(&[divisor]).unwrap()
                    } else {
                        Tensor::from_slice(&[divisor as f32]).unwrap()
                    }
                    .reshape(&[])
                    .unwrap()
                    .requires_grad(demand & 2 != 0)
                    .unwrap();

                    let output = dividend.fmod(&divisor).unwrap();
                    assert_values(&output, &[left % narrow]);
                    backward(&output, &[seed]);

                    if demand & 1 != 0 {
                        assert_values(&dividend.grad().unwrap(), &[seed]);
                    } else {
                        assert!(dividend.grad().is_none());
                    }

                    if demand & 2 != 0 {
                        let gradient = divisor.grad().unwrap();
                        assert_eq!(gradient.shape(), []);
                        assert_eq!(gradient.dtype().identity(), divisor.dtype().identity());
                        let expected = values(&half(&[-seed * quotient], &[1], dtype))[0];
                        // Scalar unbroadcasting is a real sum, initialized with positive zero.
                        let expected = 0.0 + expected;

                        if wide {
                            let actual = gradient.to_vec::<f64>().unwrap()[0];
                            let expected = f64::from(expected);
                            assert!(
                                actual.to_bits() == expected.to_bits()
                                    || (actual.is_nan() && expected.is_nan()),
                                "{actual} vs {expected}"
                            );
                        } else {
                            let actual = gradient.to_vec::<f32>().unwrap()[0];
                            assert!(
                                actual.to_bits() == expected.to_bits()
                                    || (actual.is_nan() && expected.is_nan()),
                                "{actual} vs {expected}"
                            );
                        }
                    } else {
                        assert!(divisor.grad().is_none());
                    }
                }
            }
        }
    }
}
