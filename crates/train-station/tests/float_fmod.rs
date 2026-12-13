//! Functional F32/F64 `fmod`: truncating values, seeded gradients, extents and execution invariance.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

fn source_index(mut position: usize, shape: &[usize]) -> usize {
    let mut index = 0;
    let mut stride = 1;

    for (&result, &operand) in RESULT_SHAPE.iter().zip(shape).rev() {
        let coordinate = position % result;
        position /= result;
        if operand != 1 {
            index += coordinate * stride;
        }
        stride *= operand;
    }

    index
}

macro_rules! float_cases {
    ($module:ident, $float:ty, $kernel:literal, $version:literal) => {
        mod $module {
            use super::*;

            fn tensor(values: &[$float], shape: &[usize]) -> Tensor {
                Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
            }

            fn assert_values(tensor: &Tensor, expected: &[$float]) {
                let actual = tensor.to_vec::<$float>().unwrap();
                assert_eq!(actual.len(), expected.len());
                for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        actual.to_bits() == expected.to_bits()
                            || (actual.is_nan() && expected.is_nan()),
                        "lane {index}: {actual:?} vs {expected:?}"
                    );
                }
            }

            fn backward(output: &Tensor, seed: &[$float]) {
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(tensor(seed, output.shape()))
                            .with_retain(false),
                    )
                    .unwrap();
            }

            #[test]
            fn rank_nine_broadcast_reduces_both_seeded_slots() {
                let left: Vec<$float> = (0..12).map(|index| index as $float - 5.5).collect();
                let right: Vec<$float> = (0..12).map(|index| [2.0, -2.0, 4.0][index % 3]).collect();
                let seed: Vec<$float> = (0..72)
                    .map(|index| [1.5, -2.0, 0.5, -0.25][index % 4])
                    .collect();
                let mut dividend_gradient = vec![0.0; 12];
                let mut divisor_gradient = vec![0.0; 12];

                let expected: Vec<$float> = seed
                    .iter()
                    .enumerate()
                    .map(|(position, &seed)| {
                        let first = source_index(position, &LEFT_SHAPE);
                        let second = source_index(position, &RIGHT_SHAPE);
                        dividend_gradient[first] += seed;
                        divisor_gradient[second] += -seed * (left[first] / right[second]).trunc();
                        left[first] % right[second]
                    })
                    .collect();

                let dividend = tensor(&left, &LEFT_SHAPE).requires_grad(true).unwrap();
                let divisor = tensor(&right, &RIGHT_SHAPE).requires_grad(true).unwrap();
                let output = dividend.fmod(&divisor).unwrap();
                assert_eq!(output.shape(), RESULT_SHAPE);
                assert_values(&output, &expected);

                backward(&output, &seed);
                let first = dividend.grad().unwrap();
                let second = divisor.grad().unwrap();

                assert_eq!(first.shape(), LEFT_SHAPE);
                assert_eq!(second.shape(), RIGHT_SHAPE);
                assert_values(&first, &dividend_gradient);
                assert_values(&second, &divisor_gradient);
            }

            #[test]
            fn four_empty_shapes_keep_typed_present_gradients_at_each_operand_shape() {
                let shapes: [(&[usize], &[usize], &[usize]); 4] = [
                    (&[0], &[1], &[0]),
                    (&[2, 0], &[2, 1], &[2, 0]),
                    (&[0, 3], &[1, 3], &[0, 3]),
                    (&[], &[0, 2], &[0, 2]),
                ];

                for (left, right, result) in shapes {
                    let count = |shape: &[usize]| shape.iter().product::<usize>();

                    for demand in 1..=3 {
                        let dividend = tensor(&vec![7.5; count(left)], left)
                            .requires_grad(demand & 1 != 0)
                            .unwrap();
                        let divisor = tensor(&vec![2.0; count(right)], right)
                            .requires_grad(demand & 2 != 0)
                            .unwrap();

                        let output = dividend.fmod(&divisor).unwrap();
                        assert_eq!(output.shape(), result);
                        assert_values(&output, &[]);
                        backward(&output, &[]);

                        for (slot, operand) in [dividend, divisor].iter().enumerate() {
                            if demand & (1 << slot) == 0 {
                                assert!(operand.grad().is_none());
                            } else {
                                let gradient = operand.grad().unwrap();
                                assert_eq!(gradient.shape(), operand.shape());
                                assert_eq!(gradient.dtype().identity(), operand.dtype().identity());
                                assert_values(&gradient, &vec![0.0; count(operand.shape())]);
                            }
                        }
                    }
                }
            }

            #[test]
            fn incompatible_extents_fail_before_evaluation_and_leave_no_gradients() {
                let dividend = tensor(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();
                let divisor = tensor(&[1.0, 2.0, 0.0], &[3]).requires_grad(true).unwrap();

                assert_eq!(
                    dividend.fmod(&divisor).err().unwrap().kind(),
                    ErrorKind::Shape
                );
                assert!(dividend.grad().is_none() && divisor.grad().is_none());
                assert_eq!(
                    tensor(&[], &[0]).fmod(&divisor).err().unwrap().kind(),
                    ErrorKind::Shape
                );

                assert_values(&dividend.fmod(&tensor(&[1.5], &[])).unwrap(), &[1.0, 0.5]);
            }

            #[test]
            fn literal_classes_keep_the_dividend_sign_and_subnormal_remainder() {
                let tiny = <$float>::from_bits(1);
                let normal = <$float>::MIN_POSITIVE;
                let max = <$float>::MAX;
                let inf = <$float>::INFINITY;
                let nan = <$float>::NAN;

                let left = [
                    7.5, -7.5, 6.0, -6.0, max, -max, tiny, -tiny, normal, -normal, 1.0, -1.0, 0.0,
                    -0.0, inf, -inf, nan,
                ];
                let right = [
                    -2.0, 2.0, 3.0, 3.0, tiny, tiny, 2.0, 2.0, 2.0, 2.0, inf, -inf, 0.0, -0.0, 2.0,
                    inf, 1.0,
                ];
                let expected = [
                    1.5, -1.5, 0.0, -0.0, 0.0, -0.0, tiny, -tiny, normal, -normal, 1.0, -1.0, nan,
                    nan, nan, nan, nan,
                ];

                assert_values(
                    &tensor(&left, &[left.len()])
                        .fmod(&tensor(&right, &[right.len()]))
                        .unwrap(),
                    &expected,
                );
            }

            #[test]
            fn signed_and_nonfinite_seeds_observe_each_requested_slot() {
                let inf = <$float>::INFINITY;
                let nan = <$float>::NAN;
                let seed = [1.5, -2.0, 0.0, -0.0, nan, inf, -inf, 0.5];
                let left = [7.5, -7.5, 1.0, -1.0, 0.0, inf, 2.0, 1.0];
                let right = [-2.0, 2.0, inf, inf, 0.0, 2.0, 0.0, nan];

                for demand in 1..=3 {
                    let dividend = tensor(&left, &[8]).requires_grad(demand & 1 != 0).unwrap();
                    let divisor = tensor(&right, &[8]).requires_grad(demand & 2 != 0).unwrap();
                    backward(&dividend.fmod(&divisor).unwrap(), &seed);

                    if demand & 1 != 0 {
                        assert_values(&dividend.grad().unwrap(), &seed);
                    } else {
                        assert!(dividend.grad().is_none());
                    }

                    if demand & 2 != 0 {
                        assert_values(
                            &divisor.grad().unwrap(),
                            &[4.5, -6.0, -0.0, -0.0, nan, -inf, inf, nan],
                        );
                    } else {
                        assert!(divisor.grad().is_none());
                    }
                }
            }

            #[test]
            fn repeated_inputs_accumulate_and_a_scalar_divisor_reduces() {
                let leaf = tensor(&[1.5, -2.0, 0.5, -0.25], &[4])
                    .requires_grad(true)
                    .unwrap();

                let output = leaf.fmod(&leaf).unwrap();
                assert_values(&output, &[0.0, -0.0, 0.0, -0.0]);
                backward(&output, &[1.5, -2.0, 0.5, -0.25]);
                assert_values(&leaf.grad().unwrap(), &[0.0; 4]);

                leaf.zero_grad().unwrap();
                let shared = leaf
                    .fmod(&tensor(&[2.0], &[]))
                    .unwrap()
                    .add(&leaf.fmod(&tensor(&[3.0], &[])).unwrap())
                    .unwrap();
                backward(&shared, &[1.5, -2.0, 0.5, -0.25]);
                assert_values(&leaf.grad().unwrap(), &[3.0, -4.0, 1.0, -0.5]);

                let divisor = tensor(&[2.0], &[]).requires_grad(true).unwrap();
                let dividend = tensor(&[7.5, -7.5], &[2]).requires_grad(true).unwrap();
                backward(&dividend.fmod(&divisor).unwrap(), &[1.5, -2.0]);

                let gradient = divisor.grad().unwrap();
                assert_eq!(gradient.shape(), []);
                assert_values(&gradient, &[-10.5]);
            }

            #[test]
            fn every_available_kernel_is_observed_and_worker_budgets_preserve_bits() {
                let features = CpuFeatures::detect();
                let mut tiers = vec!["scalar"];

                if features.sse2() {
                    tiers.push("sse");
                }
                if features.avx2() && features.fma() {
                    tiers.push("avx2");
                }
                if features.avx512f() && features.fma() {
                    tiers.push("avx512");
                }

                let mut baseline = None;

                for tier in tiers {
                    let kernel = format!("{}_{tier}", $kernel);
                    let version = if $kernel == "fmod_cpu" && tier != "scalar" {
                        "1.0.0"
                    } else {
                        $version
                    };

                    // A three-core host (a macOS ARM64 runner) grants no team of four.
                    let granted = {
                        let probe = Runtime::builder()
                            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                            .install(BuiltinCpuProvider)
                            .unwrap()
                            .build()
                            .unwrap();
                        probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32
                    };
                    for requested_workers in [1, 4]
                        .into_iter()
                        .filter(|&workers| !cfg!(feature = "parallel") || workers <= granted)
                    {
                        let admitted_workers = if cfg!(feature = "parallel") {
                            requested_workers
                        } else {
                            1
                        };

                        let runtime = Runtime::builder()
                            .cpu_features(train_station::runtime::CpuFeatures::ALL)
                            .cpu_execution(
                                CpuExecutionOptions::new().with_max_workers(requested_workers),
                            )
                            .dispatch_trace_limit(8)
                            .dispatch_mode(DispatchMode::force(&kernel, version))
                            .install(BuiltinCpuProvider)
                            .unwrap()
                            .build()
                            .unwrap();

                        assert_eq!(
                            runtime
                                .cpu_executor()
                                .client_worker_limit(runtime.cpu_client()),
                            admitted_workers as usize
                        );

                        runtime.enter(|| {
                            let count = 1_048_593;
                            let left: Vec<$float> = (0..count)
                                .map(|index| (index % 31) as $float - 15.5)
                                .collect();
                            let right: Vec<$float> = (0..count)
                                .map(|index| [2.0, -2.0, 4.0][index % 3])
                                .collect();

                            let dividend = tensor(&left, &[count]).requires_grad(true).unwrap();
                            let divisor = tensor(&right, &[count]).requires_grad(true).unwrap();
                            let output = dividend.fmod(&divisor).unwrap();
                            let values = output.to_vec::<$float>().unwrap();

                            let expected: Vec<$float> = left
                                .iter()
                                .zip(&right)
                                .map(|(&left, &right)| left % right)
                                .collect();

                            assert_values(&output, &expected);

                            let paths = runtime.selected_paths();
                            assert_eq!(paths.len(), 1, "{paths:?}");
                            assert_eq!(paths[0].name, kernel);
                            assert_eq!(paths[0].version, version);
                            assert_eq!(paths[0].workers(), admitted_workers);
                            assert_eq!(paths[0].parameters().workers(), admitted_workers);

                            let mut bits: Vec<_> =
                                values.iter().map(|value| value.to_bits()).collect();
                            backward(&output, &vec![0.5; count]);

                            for gradient in [dividend.grad().unwrap(), divisor.grad().unwrap()] {
                                bits.extend(
                                    gradient
                                        .to_vec::<$float>()
                                        .unwrap()
                                        .iter()
                                        .map(|value| value.to_bits()),
                                );
                            }

                            match &baseline {
                                Some(baseline) => assert_eq!(&bits, baseline),
                                None => baseline = Some(bits),
                            }
                        });
                    }
                }
            }
        }
    };
}

float_cases!(f32_cases, f32, "fmod_cpu", "1.0.0");
float_cases!(f64_cases, f64, "fmod_f64_cpu", "1.0.0");
