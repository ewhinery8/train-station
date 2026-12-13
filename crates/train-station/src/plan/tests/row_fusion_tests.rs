//! Actual structured row paths, retained ordinals and complete source fallbacks.

use crate::ops::{Add, LogSoftmax, Softmax, shared::tests::test_support::bits};
use crate::plan::{
    Fusion,
    compile::tests::{spec, traced_runtime},
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BuiltinCpuProvider, Runtime, Tensor};

fn ordinary(runtime: &Runtime, source: &Fusion, inputs: &[&Tensor]) -> Vec<Vec<u32>> {
    runtime.without_fusion(|| {
        source
            .apply_unfused(runtime, inputs)
            .unwrap()
            .iter()
            .map(bits)
            .collect()
    })
}

fn source(
    runtime: &Runtime,
    inputs: [&Tensor; 2],
    (log, dim, retained): (bool, isize, bool),
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let left = builder.input(spec(inputs[0])).unwrap();
    let right = builder.input(spec(inputs[1])).unwrap();
    let add = builder.operation(Add, &[left, right]).unwrap()[0];

    let output = if log {
        builder.operation(LogSoftmax::new(dim), &[add]).unwrap()[0]
    } else {
        builder.operation(Softmax::new(dim), &[add]).unwrap()[0]
    };

    builder
        .finish(&if retained {
            vec![add, output]
        } else {
            vec![output]
        })
        .unwrap()
}

#[test]
fn row_producers_match_every_output_and_bound_configuration() {
    for features in [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(true),
        CpuFeatures::detect().with_fma(false),
        CpuFeatures::detect(),
    ] {
        let runtime = traced_runtime(features, 4, false);
        runtime.enter(|| {
            for extent in [0, 1, 7, 8, 9, 63, 64, 65, 1023, 1024, 1025, 3073] {
                let left = Tensor::from_iter(
                    (0..extent * 4).map(|index| (index % 29) as f32 * 0.125 - 1.75),
                    &[extent, 4],
                )
                .unwrap()
                .transpose(0, 1)
                .unwrap();
                let right = Tensor::from_slice(&[0.25f32, -0.5, 1.0, -2.0])
                    .unwrap()
                    .reshape(&[4, 1])
                    .unwrap();

                for log in [false, true] {
                    for dim in [0, -1] {
                        for retained in [false, true] {
                            let source = source(&runtime, [&left, &right], (log, dim, retained));
                            let inputs = [&left, &right];
                            let expected = ordinary(&runtime, &source, &inputs);

                            let binding = super::super::region::bind_nodes(
                                &source,
                                inputs.iter().map(|input| spec(input)).collect(),
                            )
                            .unwrap();

                            let plan = super::super::reduction::compile_structured(
                                &runtime,
                                binding.region(&source),
                            )
                            .unwrap();

                            if left.numel() == 0 {
                                assert!(plan.is_none());
                                assert_eq!(
                                    source
                                        .apply(&runtime, &inputs)
                                        .unwrap()
                                        .iter()
                                        .map(bits)
                                        .collect::<Vec<_>>(),
                                    expected
                                );
                                continue;
                            }

                            let plan = plan.unwrap();
                            let super::super::Extension::Structured(schedule) = &plan.extension
                            else {
                                panic!("row schedule missing");
                            };

                            for configuration in schedule.configurations.clone() {
                                let mut plan = super::super::reduction::compile_structured(
                                    &runtime,
                                    binding.region(&source),
                                )
                                .unwrap()
                                .unwrap();
                                plan.configuration = configuration;
                                let artifact = plan.into_executable(&runtime).unwrap();

                                runtime.clear_selected_paths();
                                let actual: Vec<_> = artifact
                                    .run(&runtime, &inputs)
                                    .unwrap()
                                    .iter()
                                    .map(bits)
                                    .collect();

                                assert_eq!(
                                    actual, expected,
                                    "{log}/{dim}/{extent}/{configuration:?}"
                                );
                                assert!(runtime.selected_paths().iter().any(|path| path.name
                                    == if log {
                                        "structured_add_log_softmax"
                                    } else {
                                        "structured_add_softmax"
                                    }
                                    && path.configuration() == configuration.identity()));
                            }
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn row_producers_preserve_special_bits_capture_and_tracked_fallback() {
    let runtime = traced_runtime(CpuFeatures::detect(), 4, false);
    runtime.enter(|| {
        let values = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffc0_1234),
            f32::from_bits(1),
            1e8,
        ];

        let left = Tensor::from_iter(
            (0..4100).map(|index| values[index % values.len()]),
            &[4, 1025],
        )
        .unwrap();
        let right = Tensor::from_slice(&[0.0f32]).unwrap();

        for log in [false, true] {
            let source = source(&runtime, [&left, &right], (log, -1, true));
            let expected = ordinary(&runtime, &source, &[&left, &right]);
            let actual = source.apply(&runtime, &[&left, &right]).unwrap();
            assert_eq!(actual.iter().map(bits).collect::<Vec<_>>(), expected);
        }

        let left = Tensor::from_iter(
            (0..4100).map(|index| (index % 19) as f32 * 0.125),
            &[4, 1025],
        )
        .unwrap();

        runtime.clear_selected_paths();
        let result = left.add(&right).unwrap().softmax(-1).unwrap();
        result.eval().unwrap();

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "structured_add_softmax")
        );

        let independent = Tensor::from_slice(&left.to_vec::<f32>().unwrap())
            .unwrap()
            .reshape(&[4, 1025])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let tracked = left.requires_grad(true).unwrap();
        let source = source(&runtime, [&tracked, &right], (true, -1, false));
        let output = source
            .apply(&runtime, &[&tracked, &right])
            .unwrap()
            .remove(0);

        let expected =
            runtime.without_fusion(|| independent.add(&right).unwrap().log_softmax(-1).unwrap());

        let seed = Tensor::from_iter(
            (0..4100).map(|index| (index % 13) as f32 * 0.125 - 0.75),
            &[4, 1025],
        )
        .unwrap();

        for pass in 0..2 {
            output
                .backward_with(crate::BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: pass == 0,
                })
                .unwrap();
            expected
                .backward_with(crate::BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: pass == 0,
                })
                .unwrap();

            assert_eq!(
                bits(&tracked.grad().unwrap()),
                bits(&independent.grad().unwrap())
            );
        }
    });
}

#[test]
fn row_failure_keeps_every_projection_private_and_source_complete() {
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new().with_threading(crate::runtime::CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let left = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let right = Tensor::from_slice(&[0.5f32]).unwrap();
        let source = source(&runtime, [&left, &right], (false, 0, true));
        let binding =
            super::super::region::bind_nodes(&source, vec![spec(&left), spec(&right)]).unwrap();
        let plan = super::super::reduction::compile_structured(&runtime, binding.region(&source))
            .unwrap()
            .unwrap();
        let artifact = plan.into_executable(&runtime).unwrap();

        super::super::reduction::FAIL_AFTER_WORK.with(|flag| flag.set(true));
        let outputs = artifact.run(&runtime, &[&left, &right]).unwrap();

        assert!(outputs.iter().all(|output| output.eval().is_err()));

        super::super::reduction::FAIL_AFTER_WORK.with(|flag| flag.set(false));

        let expected = ordinary(&runtime, &source, &[&left, &right]);
        let actual = source.apply(&runtime, &[&left, &right]).unwrap();
        assert_eq!(actual.iter().map(bits).collect::<Vec<_>>(), expected);
    });
}

/// Qualifies the incumbent before selecting one-block reuse in a measured experiment.
#[test]
fn softmax_single_block_reuse_matches_source() {
    let block = crate::ops::shared::canonical::BLOCK;

    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = traced_runtime(features, 4, false);
        runtime.enter(|| {
            for extent in [block - 1, block, block + 1] {
                let mut values: Vec<f32> = (0..4 * extent)
                    .map(|index| (index % 37) as f32 * 0.125 - 2.0)
                    .collect();
                values[extent..2 * extent].fill(f32::NEG_INFINITY);
                values[3 * extent - 1] = f32::INFINITY;
                values[4 * extent - 1] = f32::from_bits(0x7fc0_1234);

                let left = Tensor::from_iter(values, &[4, extent]).unwrap();
                let right = Tensor::from_slice(&[0.25f32, -0.5, 0.0, -0.0])
                    .unwrap()
                    .reshape(&[4, 1])
                    .unwrap();

                for log in [false, true] {
                    for retained in [false, true] {
                        let source = source(&runtime, [&left, &right], (log, -1, retained));
                        let inputs = [&left, &right];
                        let expected = ordinary(&runtime, &source, &inputs);

                        let binding = super::super::region::bind_nodes(
                            &source,
                            inputs.iter().map(|input| spec(input)).collect(),
                        )
                        .unwrap();

                        let plan = super::super::reduction::compile_structured(
                            &runtime,
                            binding.region(&source),
                        )
                        .unwrap()
                        .unwrap();
                        let super::super::Extension::Structured(schedule) = &plan.extension else {
                            panic!("row schedule missing");
                        };

                        for configuration in schedule.configurations.clone() {
                            let mut plan = super::super::reduction::compile_structured(
                                &runtime,
                                binding.region(&source),
                            )
                            .unwrap()
                            .unwrap();
                            plan.configuration = configuration;
                            let artifact = plan.into_executable(&runtime).unwrap();

                            runtime.clear_selected_paths();
                            let actual: Vec<_> = artifact
                                .run(&runtime, &inputs)
                                .unwrap()
                                .iter()
                                .map(bits)
                                .collect();

                            assert_eq!(
                                actual, expected,
                                "extent {extent}, log {log}, retained {retained}, {configuration:?}"
                            );
                            assert!(runtime.selected_paths().iter().any(|path| path.name
                                == if log {
                                    "structured_add_log_softmax"
                                } else {
                                    "structured_add_softmax"
                                }
                                && path.configuration() == configuration.identity()));
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn empty_rows_do_not_construct_unrepresentable_reduction_metadata() {
    let huge = usize::MAX / 8 + 1;
    let shape = [huge, huge, 0];
    let input = Tensor::zeros(&shape).unwrap().requires_grad(true).unwrap();

    let output = input.softmax(-1).unwrap();
    assert!(output.to_vec::<f32>().unwrap().is_empty());

    output
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::zeros(&shape).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(input.grad().unwrap().shape(), shape);
    assert!(input.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
}
