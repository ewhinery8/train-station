//! Real moment dtype contracts, independent dyadic expectations, and execution invariance.

use crate::dtype::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, F64_DTYPE};
use crate::gradtrack::{
    BackwardOptions, Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin,
};
use crate::kernel::DispatchMode;
use crate::layout::SliceRange;
use crate::ops::{
    std_dev::Std,
    var::storage::{MomentFloat, MomentStorage},
    var::{Var, VarOptions},
};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

const DTYPES: [&Dtype; 3] = [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE];

fn evaluate(input: &Tensor, options: &VarOptions, take_sqrt: bool) -> Tensor {
    if take_sqrt {
        input.std_dims(options).unwrap()
    } else {
        input.var_dims(options).unwrap()
    }
}

fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

#[test]
fn real_moments_keep_dtype_and_axes_with_exact_dyadic_results() {
    for dtype in DTYPES {
        let input = Tensor::from_iter([1.0f64, 3.0, 5.0, 7.0, 4.0, 4.0, 4.0, 4.0], &[2, 4])
            .unwrap()
            .cast(dtype)
            .unwrap();
        for take_sqrt in [false, true] {
            let output = evaluate(&input, &VarOptions::new(vec![-1], true, 0), take_sqrt);

            assert_eq!(output.dtype().identity(), dtype.identity());
            assert_eq!(output.shape(), &[2, 1]);

            let expected = if take_sqrt { 5.0f64.sqrt() } else { 5.0 };
            let expected = values(
                &Tensor::from_slice(&[expected, 0.0])
                    .unwrap()
                    .cast(dtype)
                    .unwrap(),
            );

            assert_eq!(values(&output), expected);
        }

        let transposed = input.transpose(0, 1).unwrap();
        let output = transposed
            .var_dims(&VarOptions::new(vec![0], false, 0))
            .unwrap();

        assert_eq!(values(&output), [5.0, 0.0]);
    }
}

#[test]
fn seeded_nonuniform_moment_vjps_keep_the_primal_dtype() {
    // Both rows have exact mean and population variance 4, so std and its seed are exact too.
    for dtype in DTYPES {
        for keepdim in [false, true] {
            for take_sqrt in [false, true] {
                let input = Tensor::from_iter([1.0f64, 5.0, -4.0, 0.0], &[2, 2])
                    .unwrap()
                    .cast(dtype)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();

                let output = evaluate(&input, &VarOptions::new(vec![1], keepdim, 0), take_sqrt);

                let seed_shape: &[usize] = if keepdim { &[2, 1] } else { &[2] };
                let seed = Tensor::from_iter([1.5f64, -2.0], seed_shape)
                    .unwrap()
                    .cast(dtype)
                    .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                let gradient = input.grad().unwrap();
                assert_eq!(gradient.dtype().identity(), dtype.identity());

                let expected = if take_sqrt {
                    [-0.75, 0.75, 1.0, -1.0]
                } else {
                    [-3.0, 3.0, 4.0, -4.0]
                };
                assert_eq!(values(&gradient), expected);
            }
        }
    }
}

#[test]
fn multiple_axes_expanded_inputs_and_strided_seeds_preserve_gradient_coordinates() {
    for dtype in DTYPES {
        for take_sqrt in [false, true] {
            let input = Tensor::from_iter([1.0f64, 3.0, 5.0, 7.0], &[1, 2, 2])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .expand(&[3, 2, 2])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = evaluate(&input, &VarOptions::new(vec![-1, 0], true, 0), take_sqrt);
            assert_eq!(output.shape(), &[1, 2, 1]);
            assert_eq!(values(&output), [1.0, 1.0]);

            let seed = Tensor::from_iter([3.0f64, 99.0, -6.0, 99.0], &[2, 2])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .transpose(0, 1)
                .unwrap()
                .slice(0, SliceRange::new(0, 1))
                .unwrap()
                .unsqueeze(2)
                .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let row = if take_sqrt {
                [-0.5, 0.5, 1.0, -1.0]
            } else {
                [-1.0, 1.0, 2.0, -2.0]
            };
            assert_eq!(values(&input.grad().unwrap()), row.repeat(3));
        }
    }
}

#[test]
fn half_moment_vjp_rounds_once_after_f32_arithmetic() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let input = Tensor::from_slice(&[0.125f32, 0.25, 1.0])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::scalar(0.75f32).unwrap().cast(dtype).unwrap();

        input
            .var_dims(&VarOptions::new(Vec::<isize>::new(), false, 0))
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let mean = (0.125f32 + 0.25 + 1.0) / 3.0;
        let expected =
            [0.125f32, 0.25, 1.0].map(|value| (2.0f64 / 3.0) as f32 * 0.75 * (value - mean));
        let expected = Tensor::from_slice(&expected).unwrap().cast(dtype).unwrap();

        assert_eq!(values(&input.grad().unwrap()), values(&expected));
    }
}

#[test]
fn empty_singleton_nonfinite_and_correction_boundaries_follow_aten() {
    for dtype in DTYPES {
        for take_sqrt in [false, true] {
            let empty = Tensor::from_iter(Vec::<f64>::new(), &[3, 0])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = evaluate(&empty, &VarOptions::new(vec![1], false, 1), take_sqrt);
            assert_eq!(output.shape(), &[3]);
            assert!(values(&output).iter().all(|value| value.is_nan()));

            let seed = Tensor::from_slice(&[1.0f64, -2.0, 3.0])
                .unwrap()
                .cast(dtype)
                .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            assert_eq!(empty.grad().unwrap().numel(), 0);

            let no_rows = Tensor::from_iter(Vec::<f64>::new(), &[0, 3])
                .unwrap()
                .cast(dtype)
                .unwrap();

            assert_eq!(
                evaluate(&no_rows, &VarOptions::new(vec![1], false, 0), take_sqrt).numel(),
                0
            );

            for (data, correction, expected) in [
                (vec![-0.0f64], 0, 0.0),
                (vec![2.0], 1, f64::NAN),
                (vec![2.0, 2.0], 3, f64::NAN),
                (vec![1.0, 3.0], 2, f64::INFINITY),
                (vec![1.0, 3.0], 3, f64::INFINITY),
                (vec![f64::INFINITY, 1.0], 0, f64::NAN),
                (vec![f64::NAN, 1.0], 0, f64::NAN),
            ] {
                let input = Tensor::from_slice(&data).unwrap().cast(dtype).unwrap();
                let result = values(&evaluate(
                    &input,
                    &VarOptions::new(vec![0], false, correction),
                    take_sqrt,
                ))[0];

                if expected.is_nan() {
                    assert!(result.is_nan());
                } else {
                    assert_eq!(result.to_bits(), expected.to_bits());
                }
            }
        }
    }
}

#[test]
fn explicit_axis_and_whole_tensor_vjp_limits_are_distinct() {
    for dtype in DTYPES {
        for take_sqrt in [false, true] {
            for correction in [2, 3] {
                for whole_tensor in [false, true] {
                    let input = Tensor::from_slice(&[1.0f64, 3.0])
                        .unwrap()
                        .cast(dtype)
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();

                    let dims = if whole_tensor { vec![] } else { vec![0] };
                    evaluate(&input, &VarOptions::new(dims, false, correction), take_sqrt)
                        .backward()
                        .unwrap();

                    let gradient = values(&input.grad().unwrap());

                    if take_sqrt && (whole_tensor || correction == 2) {
                        assert!(gradient.iter().all(|value| value.is_nan()));
                    } else if take_sqrt {
                        assert!(gradient.iter().all(|value| *value == 0.0));
                    } else if whole_tensor {
                        assert_eq!(gradient, [f64::INFINITY, f64::INFINITY]);
                    } else if correction == 2 {
                        assert_eq!(gradient, [f64::NEG_INFINITY, f64::INFINITY]);
                    } else {
                        assert_eq!(gradient, [2.0, -2.0]);
                    }
                }
            }
        }
    }
}

#[test]
fn zero_standard_deviation_has_zero_seeded_gradient() {
    for dtype in DTYPES {
        let input = Tensor::from_slice(&[4.0f64, 4.0, 4.0])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::scalar(-3.0f64).unwrap().cast(dtype).unwrap();

        input
            .std_dims(&VarOptions::new(vec![0], false, 0))
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert!(
            values(&input.grad().unwrap())
                .iter()
                .all(|value| *value == 0.0)
        );
    }
}

#[test]
fn requested_moment_rules_drop_saves_and_work_without_input_demand() {
    let options = VarOptions::new(vec![0], false, 1);

    for rule in [Var::REQUESTED.unwrap(), Std::REQUESTED.unwrap()] {
        let empty = RequestedInputs::from_ordinals(&[]);
        for origin in [SavedOrigin::input(0), SavedOrigin::output(0)] {
            assert_eq!((rule.save)(&options, empty, origin), SaveKind::None);
        }

        let request = RequestedVjp::new(empty, &[], &[]);
        assert!((rule.vjp)(&options, request).unwrap().is_empty());

        let demand = RequestedInputs::from_ordinals(&[0]);
        assert_eq!(
            (rule.save)(&options, demand, SavedOrigin::input(0)),
            SaveKind::Tensor
        );
    }
}

fn runtime(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .fusion(false)
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn typed_input<E: MomentStorage>(extent: usize, gathered: bool) -> Tensor {
    let shape = if gathered {
        [extent + 1, 3]
    } else {
        [3, extent + 1]
    };

    let input = Tensor::from_iter(
        (0..shape[0] * shape[1])
            .map(|index| E::compress(E::Float::from_f64(1.0 + (index * 13 % 31) as f64 / 64.0))),
        &shape,
    )
    .unwrap();

    if gathered {
        input
            .slice(0, SliceRange::new(1, extent + 1))
            .unwrap()
            .transpose(0, 1)
            .unwrap()
    } else {
        input.slice(1, SliceRange::new(1, extent + 1)).unwrap()
    }
}

fn observe<E: MomentStorage>(extent: usize, gathered: bool, take_sqrt: bool) -> Vec<u64> {
    let input = typed_input::<E>(extent, gathered)
        .requires_grad(true)
        .unwrap();
    let output = evaluate(&input, &VarOptions::new(vec![1], false, 0), take_sqrt);
    let mut observed: Vec<_> = output
        .to_vec::<E>()
        .unwrap()
        .into_iter()
        .map(|value| value.expand().to_f64().to_bits())
        .collect();

    let seed = Tensor::from_iter(
        [1.0, -0.5, 2.0].map(|value| E::compress(E::Float::from_f64(value))),
        &[3],
    )
    .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    observed.extend(
        input
            .grad()
            .unwrap()
            .to_vec::<E>()
            .unwrap()
            .into_iter()
            .map(|value| value.expand().to_f64().to_bits()),
    );

    observed
}

fn check_dispatches<E: MomentStorage>() {
    for take_sqrt in [false, true] {
        let names = if take_sqrt {
            [
                "std_cpu_scalar",
                "std_cpu_sse",
                "std_cpu_avx2",
                "std_cpu_avx512",
            ]
        } else {
            [
                "var_cpu_scalar",
                "var_cpu_sse",
                "var_cpu_avx2",
                "var_cpu_avx512",
            ]
        };

        let scalar = runtime(names[0], 1);
        let paths = [
            None,
            Some(crate::ops::shared::simd::Isa::Sse),
            Some(crate::ops::shared::simd::Isa::Avx2),
            Some(crate::ops::shared::simd::Isa::Avx512),
        ];

        for (kernel, isa) in names.into_iter().zip(paths) {
            if isa.is_some_and(|isa| !isa.host_available()) {
                continue;
            }

            for workers in [1, 2, 4] {
                let candidate = runtime(kernel, workers);
                for extent in [
                    0, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024,
                    1025, 16385,
                ] {
                    for gathered in [false, true] {
                        let expected = scalar.enter(|| observe::<E>(extent, gathered, take_sqrt));
                        let actual = candidate.enter(|| observe::<E>(extent, gathered, take_sqrt));

                        assert_eq!(
                            actual, expected,
                            "{kernel}, workers={workers}, extent={extent}, gathered={gathered}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn typed_moment_leaves_and_vjps_are_bitwise_invariant() {
    check_dispatches::<f64>();
    check_dispatches::<F16>();
    check_dispatches::<Bf16>();
}

#[test]
fn moment_configuration_isa_matches_the_typed_vector_body() {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::TensorSpec;

    for dtype in DTYPES {
        let input = crate::tensor::Layout::from_shape(&[3, 65], dtype.element_stride()).unwrap();
        let output = crate::tensor::Layout::from_shape(&[3], dtype.element_stride()).unwrap();
        let inputs = [TensorSpec::new(
            dtype.identity(),
            &input,
            crate::runtime::CPU_DEVICE,
        )];
        let outputs = [TensorSpec::new(
            dtype.identity(),
            &output,
            crate::runtime::CPU_DEVICE,
        )];
        let query = ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: crate::operation::Numerics::STRICT,
            },
            None,
            4,
        );

        for lane in [
            IsaLane::Scalar,
            IsaLane::Sse,
            IsaLane::Avx2,
            IsaLane::Avx512,
        ] {
            let configurations =
                crate::ops::var::moment_configs(&VarOptions::new(vec![1], false, 0), query, lane);

            assert!(!configurations.is_empty());
            assert!(
                configurations
                    .as_slice()
                    .iter()
                    .all(|configuration| configuration.isa() == lane)
            );

            let accumulator_bytes = if dtype.identity() == F64_DTYPE.identity() {
                8
            } else {
                4
            };

            for configuration in configurations.as_slice() {
                assert_eq!(configuration.work().dtype_bytes(), accumulator_bytes);
                assert_eq!(
                    configuration.work().lane_width(),
                    lane.lanes(usize::from(accumulator_bytes)) as u16
                );
            }

            // Existing half adapters still run scalar arithmetic despite their entry name.
            if accumulator_bytes == 4 {
                assert!(
                    crate::kernel::reduction_tree_chunks(query, lane, 65)
                        .as_slice()
                        .iter()
                        .all(|configuration| configuration.isa() == IsaLane::Scalar)
                );
            }
        }
    }
}
