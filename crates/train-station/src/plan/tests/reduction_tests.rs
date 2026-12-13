//! Strict structured patterns, retained source ordinals and bounded execution.
#[cfg(feature = "parallel")]
use crate::BuiltinCpuProvider;
use crate::ops::{Add, Matmul, Mul, Relu, Sum, shared::tests::test_support::bits};
use crate::plan::{
    Fusion,
    compile::tests::{spec, traced_runtime},
};
#[cfg(feature = "parallel")]
use crate::runtime::CpuExecutionOptions;
use crate::runtime::CpuFeatures;
use crate::{Runtime, Tensor};
fn compare(runtime: &Runtime, fusion: &Fusion, (inputs, path): (&[&Tensor], &str)) {
    let expected = runtime
        .without_fusion(|| fusion.apply_unfused(runtime, inputs))
        .unwrap();
    let expected: Vec<_> = expected.iter().map(bits).collect();

    runtime.clear_selected_paths();
    let actual = fusion.apply(runtime, inputs).unwrap();

    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(&bits(actual), expected);
    }

    assert!(
        runtime
            .selected_paths()
            .iter()
            .any(|selected| selected.name == path),
        "{:?}",
        runtime.selected_paths()
    );
}

#[test]
fn structured_product_boundaries_strides_broadcast_and_retained_outputs() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        for workers in [1, 4] {
            let runtime = traced_runtime(features, workers, workers == 1);
            runtime.enter(|| {
                for length in [0, 1, 7, 8, 9, 63, 64, 65, 1023, 1024, 1025, 16385] {
                    let left = Tensor::from_iter(
                        (0..length).map(|index| (index % 31) as f32 * 0.125 - 2.0),
                        &[length],
                    )
                    .unwrap();
                    let right = Tensor::from_iter(
                        (0..length).map(|index| (index % 17) as f32 * -0.25 + 1.0),
                        &[length],
                    )
                    .unwrap();

                    for retained in [false, true] {
                        let mut builder = Fusion::builder(&runtime);
                        let x = builder.input(spec(&left)).unwrap();
                        let y = builder.input(spec(&right)).unwrap();
                        let product = builder.operation(Mul, &[x, y]).unwrap()[0];
                        let sum = builder.operation(Sum, &[product]).unwrap()[0];
                        let fusion = builder
                            .finish(&if retained {
                                vec![product, sum]
                            } else {
                                vec![sum]
                            })
                            .unwrap();
                        compare(
                            &runtime,
                            &fusion,
                            (&[&left, &right], "structured_product_sum"),
                        );
                    }
                }

                let left = Tensor::from_iter((0..77).map(|i| i as f32 * 0.25), &[7, 11])
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();
                let right = Tensor::from_iter((0..7).map(|i| i as f32 - 2.0), &[7]).unwrap();

                let mut builder = Fusion::builder(&runtime);
                let x = builder.input(spec(&left)).unwrap();
                let y = builder.input(spec(&right)).unwrap();
                let product_slot = builder.operation(Mul, &[x, y]).unwrap()[0];
                let sum_slot = builder.operation(Sum, &[product_slot]).unwrap()[0];

                compare(
                    &runtime,
                    &builder.finish(&[sum_slot, product_slot]).unwrap(),
                    (&[&left, &right], "structured_product_sum"),
                );
            });
        }
    }
}

#[test]
fn structured_epilogue_rectangular_batch_bias_empty_k_and_retained_outputs() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        for workers in [1, 4] {
            let runtime = traced_runtime(features, workers, workers == 1);
            runtime.enter(|| {
                for (rows, k, columns) in [
                    (0, 3, 7),
                    (3, 0, 7),
                    (3, 1, 1),
                    (6, 19, 16),
                    (7, 33, 17),
                    (13, 259, 33),
                ] {
                    let left = Tensor::from_iter(
                        (0..2 * rows * k).map(|i| (i % 13) as f32 * 0.125 - 0.5),
                        &[2, rows, k],
                    )
                    .unwrap();
                    let right = Tensor::from_iter(
                        (0..k * columns).map(|i| (i % 17) as f32 * 0.0625 - 0.25),
                        &[1, k, columns],
                    )
                    .unwrap();

                    for shape in [
                        vec![],
                        vec![columns],
                        vec![2, 1, columns],
                        vec![2, rows, columns],
                    ] {
                        let count = shape.iter().product::<usize>();
                        let bias = Tensor::from_iter(
                            (0..count).map(|i| (i % 7) as f32 * 0.25 - 0.5),
                            &shape,
                        )
                        .unwrap();

                        for retained in [false, true] {
                            for bias_first in [false, true] {
                                let mut builder = Fusion::builder(&runtime);
                                let x = builder.input(spec(&left)).unwrap();
                                let y = builder.input(spec(&right)).unwrap();
                                let bias_slot = builder.input(spec(&bias)).unwrap();
                                let mm = builder
                                    .operation(Matmul::new(false, false), &[x, y])
                                    .unwrap()[0];
                                let added = builder
                                    .operation(
                                        Add,
                                        &if bias_first {
                                            [bias_slot, mm]
                                        } else {
                                            [mm, bias_slot]
                                        },
                                    )
                                    .unwrap()[0];
                                let relu = builder.operation(Relu, &[added]).unwrap()[0];
                                let fusion = builder
                                    .finish(&if retained {
                                        vec![added, relu, mm]
                                    } else {
                                        vec![relu]
                                    })
                                    .unwrap();

                                compare(
                                    &runtime,
                                    &fusion,
                                    (&[&left, &right, &bias], "structured_matmul_relu"),
                                );
                            }
                        }
                    }
                }
            });
        }
    }
}

#[test]
fn structured_special_values_fallback_identity_tracking_and_automatic_capture() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = traced_runtime(features, 1, true);
        runtime.enter(|| {
            let period = [
                0.0f32,
                -0.0,
                1.0,
                -1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7fc12345),
                f32::from_bits(0xff812345),
                f32::from_bits(1),
            ];

            let left = Tensor::from_iter(period.into_iter().cycle().take(1031), &[1031]).unwrap();
            let right =
                Tensor::from_iter(period.into_iter().rev().cycle().take(1031), &[1031]).unwrap();

            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&left)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            let product = builder.operation(Mul, &[x, y]).unwrap()[0];
            let sum = builder.operation(Sum, &[product]).unwrap()[0];

            compare(
                &runtime,
                &builder.finish(&[sum, product]).unwrap(),
                (&[&left, &right], "structured_product_sum"),
            );

            let left_value =
                Tensor::from_iter(period.into_iter().cycle().take(35), &[5, 7]).unwrap();
            let right_value =
                Tensor::from_iter(period.into_iter().cycle().take(63), &[7, 9]).unwrap();
            let bias = Tensor::from_iter(period, &[9]).unwrap();

            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&left_value)).unwrap();
            let y = builder.input(spec(&right_value)).unwrap();
            let z = builder.input(spec(&bias)).unwrap();
            let mm = builder
                .operation(Matmul::new(false, false), &[x, y])
                .unwrap()[0];
            let add = builder.operation(Add, &[mm, z]).unwrap()[0];
            let relu = builder.operation(Relu, &[add]).unwrap()[0];

            compare(
                &runtime,
                &builder.finish(&[mm, add, relu]).unwrap(),
                (
                    &[&left_value, &right_value, &bias],
                    "structured_matmul_relu",
                ),
            );

            let left =
                Tensor::from_iter((0..2049).map(|i| (i % 13) as f32 * 0.125), &[2049]).unwrap();
            let right =
                Tensor::from_iter((0..2049).map(|i| (i % 7) as f32 * -0.25), &[2049]).unwrap();

            runtime.clear_selected_paths();
            let actual = left.mul(&right).unwrap().sum().unwrap();

            let expected = runtime.without_fusion(|| {
                left.mul(&right)
                    .unwrap()
                    .sum()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
            });

            assert_eq!(actual.to_vec::<f32>().unwrap(), expected);
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "structured_product_sum")
            );

            let tracked = left.requires_grad(true).unwrap();
            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&tracked)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            let product = builder.operation(Mul, &[x, y]).unwrap()[0];
            let sum = builder.operation(Sum, &[product]).unwrap()[0];
            let definition = builder.finish(&[sum, product]).unwrap();
            let output = definition.apply(&runtime, &[&tracked, &right]).unwrap();

            output[0]
                .backward_with(crate::BackwardOptions {
                    seed: Some(Tensor::scalar(-0.5f32).unwrap()),
                    retain: false,
                })
                .unwrap();

            let expected: Vec<_> = right
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| (f64::from(*value) * -0.5) as f32)
                .collect();

            assert_eq!(tracked.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        });
    }
}

#[test]
fn structured_all_ordinals_remain_private_on_failure_and_stale_source_is_complete() {
    let runtime = traced_runtime(CpuFeatures::detect(), 1, true);
    runtime.enter(|| {
        let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let y = Tensor::from_slice(&[0.5f32, 1.0, -2.0]).unwrap();

        let mut builder = Fusion::builder(&runtime);
        let left_value = builder.input(spec(&x)).unwrap();
        let right_value = builder.input(spec(&y)).unwrap();
        let product_slot = builder.operation(Mul, &[left_value, right_value]).unwrap()[0];
        let sum_slot = builder.operation(Sum, &[product_slot]).unwrap()[0];
        let source = builder.finish(&[sum_slot, product_slot]).unwrap();
        let binding = super::super::region::bind_nodes(&source, vec![spec(&x), spec(&y)]).unwrap();
        let artifact =
            super::super::reduction::compile_structured(&runtime, binding.region(&source))
                .unwrap()
                .unwrap()
                .into_executable(&runtime)
                .unwrap();

        let before = runtime.memory_stats().requested_live_bytes();
        let outputs = artifact.run(&runtime, &[&x, &y]).unwrap();

        super::super::reduction::FAIL_AFTER_WORK.with(|flag| flag.set(true));
        let failure = outputs[1].eval();
        super::super::reduction::FAIL_AFTER_WORK.with(|flag| flag.set(false));

        assert_eq!(
            failure.expect_err("injected failure").kind(),
            crate::ErrorKind::Execution
        );
        assert_eq!(
            outputs[0].eval().expect_err("injected failure").kind(),
            crate::ErrorKind::Execution
        );

        drop(outputs);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), before);

        runtime.cpu_executor().refresh_topology().unwrap();
        assert!(!artifact.is_current(&runtime));
        let mut outputs = artifact.run(&runtime, &[&x, &y]).unwrap();
        let product = outputs.remove(1);
        drop(outputs);

        assert_eq!(product.to_vec::<f32>().unwrap(), vec![0.5, 2.0, -6.0]);
        assert_eq!(x.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);

        let mut builder = Fusion::builder(&runtime);
        let left_value = builder.input(spec(&x)).unwrap();
        let right_value = builder.input(spec(&y)).unwrap();
        let product_slot = builder.operation(Mul, &[left_value, right_value]).unwrap()[0];
        let sum_slot = builder.operation(Sum, &[product_slot]).unwrap()[0];
        let duplicate = builder.finish(&[sum_slot, sum_slot, product_slot]).unwrap();

        let output = duplicate.apply(&runtime, &[&x, &y]).unwrap();
        assert!(std::rc::Rc::ptr_eq(output[0].value(), output[1].value()));
        assert_eq!(output[2].to_vec::<f32>().unwrap(), vec![0.5, 2.0, -6.0]);

        // A pending external whose evaluation fails: an out-of-range gather index is an `Index`
        // error at realization (`log(-1)` served here until `log` became total).
        let negative = Tensor::from_slice(&[1.0f32])
            .unwrap()
            .gather(0, &Tensor::from_slice(&[7i64]).unwrap())
            .unwrap();

        let mut builder = Fusion::builder(&runtime);
        let left_value = builder.input(spec(&x)).unwrap();
        let right_value = builder.input(spec(&y)).unwrap();
        let third_slot = builder.input(spec(&negative)).unwrap();
        let product_slot = builder.operation(Mul, &[left_value, right_value]).unwrap()[0];
        builder.operation(crate::ops::Neg, &[third_slot]).unwrap();
        let sum_slot = builder.operation(Sum, &[product_slot]).unwrap()[0];

        assert_eq!(
            builder
                .finish(&[sum_slot])
                .unwrap()
                .apply(&runtime, &[&x, &y, &negative])
                .expect_err("external failure")
                .kind(),
            crate::ErrorKind::Index
        );
    });
}

#[test]
fn ordinary_epilogue_capture_respects_external_consumers() {
    let runtime = traced_runtime(CpuFeatures::detect(), 1, true);
    runtime.enter(|| {
        let left = Tensor::ones(&[33, 3]).unwrap();
        let right = Tensor::ones(&[3, 33]).unwrap();
        let bias = Tensor::from_iter(std::iter::repeat_n(-1.0f32, 33), &[33]).unwrap();

        runtime.clear_selected_paths();
        let result = left
            .matmul(&right)
            .unwrap()
            .add(&bias)
            .unwrap()
            .relu()
            .unwrap();

        assert_eq!(result.to_vec::<f32>().unwrap(), vec![2.0; 1089]);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "structured_matmul_relu")
        );

        let retained = left.matmul(&right).unwrap();
        runtime.clear_selected_paths();
        let result = retained.add(&bias).unwrap().relu().unwrap();
        assert_eq!(result.to_vec::<f32>().unwrap(), vec![2.0; 1089]);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "structured_matmul_relu")
        );

        assert_eq!(retained.to_vec::<f32>().unwrap(), vec![3.0; 1089]);
    });
}

/// Source graph and operands of one structured pattern: sum(mul) or matmul/add/relu.
fn case(runtime: &Runtime, epilogue: Option<(usize, usize, usize)>) -> (Fusion, Vec<Tensor>) {
    let epilogue_dims = epilogue;
    let epilogue = epilogue.is_some();
    let (rows, depth, columns) = epilogue_dims.unwrap_or((0, 0, 0));

    let (left_shape, right_shape) = if epilogue {
        (vec![rows, depth], vec![depth, columns])
    } else {
        (vec![65537], vec![65537])
    };

    let left = Tensor::from_iter(
        (0..left_shape.iter().product::<usize>()).map(|i| (i % 17) as f32 * 0.125 - 1.0),
        &left_shape,
    )
    .unwrap();
    let right = Tensor::from_iter(
        (0..right_shape.iter().product::<usize>()).map(|i| (i % 13) as f32 * 0.0625 - 0.25),
        &right_shape,
    )
    .unwrap();

    let bias = Tensor::ones(&[columns.max(1)]).unwrap();

    let mut builder = Fusion::builder(runtime);
    let x = builder.input(spec(&left)).unwrap();
    let y = builder.input(spec(&right)).unwrap();

    if epilogue {
        let z = builder.input(spec(&bias)).unwrap();
        let mm = builder
            .operation(Matmul::new(false, false), &[x, y])
            .unwrap()[0];
        let add = builder.operation(Add, &[mm, z]).unwrap()[0];
        let relu = builder.operation(Relu, &[add]).unwrap()[0];
        let source = builder.finish(&[mm, add, relu]).unwrap();
        (source, vec![left, right, bias])
    } else {
        let product = builder.operation(Mul, &[x, y]).unwrap()[0];
        let sum = builder.operation(Sum, &[product]).unwrap()[0];
        let source = builder.finish(&[sum, product]).unwrap();
        (source, vec![left, right])
    }
}

#[test]
fn every_structured_schedule_matches_the_complete_source_bitwise() {
    let runtime = traced_runtime(CpuFeatures::detect(), 4, false);
    runtime.enter(|| {
        for epilogue in [None, Some((65, 67, 33))] {
            let (source, tensors) = case(&runtime, epilogue);
            let inputs: Vec<&Tensor> = tensors.iter().collect();

            let expected = source
                .apply_unfused(&runtime, &inputs)
                .unwrap()
                .iter()
                .map(bits)
                .collect::<Vec<_>>();

            let binding = super::super::region::bind_nodes(
                &source,
                inputs.iter().map(|input| spec(input)).collect(),
            )
            .unwrap();

            let plan =
                super::super::reduction::compile_structured(&runtime, binding.region(&source))
                    .unwrap()
                    .unwrap();
            let super::super::Extension::Structured(schedule) = &plan.extension else {
                unreachable!()
            };
            let configurations = schedule.configurations.clone();
            for configuration in configurations {
                let mut plan =
                    super::super::reduction::compile_structured(&runtime, binding.region(&source))
                        .unwrap()
                        .unwrap();
                plan.configuration = configuration;
                let artifact = plan.into_executable(&runtime).unwrap();

                runtime.clear_selected_paths();
                let actual = artifact
                    .run(&runtime, &inputs)
                    .unwrap()
                    .iter()
                    .map(bits)
                    .collect::<Vec<_>>();

                assert_eq!(actual, expected, "{configuration:?}");
                assert!(runtime.selected_paths().iter().any(|path| {
                    path.name.starts_with("structured_")
                        && path.configuration() == configuration.identity()
                        && path.workers() == configuration.workers()
                        && path.tile_m() == configuration.tile_m()
                        && path.tile_n() == configuration.tile_n()
                        && path.tile_k() == configuration.tile_k()
                        && path.fallback() == crate::kernel::FallbackReason::Selected
                }));
            }
        }
    });
}

#[test]
#[cfg(feature = "parallel")]
fn a_smaller_grant_binds_a_complete_schedule_and_the_path_records_it() {
    let options = CpuExecutionOptions::new().with_max_workers(4);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::try_new(options.clone()).unwrap());
    let runtime = Runtime::builder()
        .cpu_features(CpuFeatures::detect())
        .cpu_execution(options)
        .cpu_executor(std::sync::Arc::clone(&executor))
        .dispatch_trace_limit(128)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for epilogue in [None, Some((384, 384, 384))] {
            let (source, tensors) = case(&runtime, epilogue);
            let inputs: Vec<&Tensor> = tensors.iter().collect();

            let expected = source
                .apply_unfused(&runtime, &inputs)
                .unwrap()
                .iter()
                .map(bits)
                .collect::<Vec<_>>();

            let binding = super::super::region::bind_nodes(
                &source,
                inputs.iter().map(|input| spec(input)).collect(),
            )
            .unwrap();

            let mut plan =
                super::super::reduction::compile_structured(&runtime, binding.region(&source))
                    .unwrap()
                    .unwrap();
            let super::super::Extension::Structured(schedule) = &plan.extension else {
                unreachable!()
            };

            let wide = *schedule
                .configurations
                .iter()
                .filter(|configuration| !configuration.force_only())
                .max_by_key(|configuration| configuration.workers())
                .unwrap();

            assert!(wide.workers() > 1, "{wide:?}");
            plan.configuration = wide;
            let artifact = plan.into_executable(&runtime).unwrap();

            executor.set_capacity(1).unwrap();
            runtime.clear_selected_paths();
            let actual = artifact
                .run(&runtime, &inputs)
                .unwrap()
                .iter()
                .map(bits)
                .collect::<Vec<_>>();

            executor.set_capacity(4).unwrap();
            assert_eq!(actual, expected);

            let paths = runtime.selected_paths();
            let path = paths
                .iter()
                .find(|path| path.name.starts_with("structured_"))
                .expect("structured path");

            assert_eq!(path.workers(), 1, "{path:?}");
            assert_eq!(path.fallback(), crate::kernel::FallbackReason::SmallerGrant);
            assert_ne!(path.configuration(), wide.identity());
        }
    });
}

#[test]
#[cfg(feature = "parallel")]
fn a_fused_product_takes_a_team_only_where_the_work_repays_the_launch() {
    let runtime = traced_runtime(CpuFeatures::detect(), 4, false);
    // Reduction teams are powers of two: a three-core host's widest is two.
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .min(4);
    if limit < 2 {
        return;
    }
    let widest = 1 << limit.ilog2();
    runtime.enter(|| {
        for (count, workers) in [
            (1025, 1),
            (65537, 1),
            (262145, 1),
            (524289, 2),
            (1048579, 4),
        ] {
            let left = Tensor::ones(&[count]).unwrap();
            let right = Tensor::ones(&[count]).unwrap();

            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&left)).unwrap();
            let y = builder.input(spec(&right)).unwrap();
            let product = builder.operation(Mul, &[x, y]).unwrap()[0];
            let sum = builder.operation(Sum, &[product]).unwrap()[0];
            let source = builder.finish(&[sum]).unwrap();
            let binding =
                super::super::region::bind_nodes(&source, vec![spec(&left), spec(&right)]).unwrap();

            let plan =
                super::super::reduction::compile_structured(&runtime, binding.region(&source))
                    .unwrap()
                    .unwrap();

            assert_eq!(plan.configuration.workers(), workers.min(widest), "{count}");

            // The wider teams stay enumerated for tuning and smaller grants.
            let super::super::Extension::Structured(schedule) = &plan.extension else {
                unreachable!()
            };

            assert_eq!(
                schedule
                    .configurations
                    .iter()
                    .any(|configuration| configuration.workers() == widest),
                count >= 65537,
                "{count}"
            );
        }
    });
}
