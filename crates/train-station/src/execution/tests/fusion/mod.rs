//! Critical discovery, rounding, failure and saved-state counterexamples.
use std::rc::Rc;

use crate::ops::shared::tests::test_support::bits;
use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn runtime(fusion: bool, workers: u32, features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .fusion(fusion)
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[derive(Clone, Copy)]
struct Ramp {
    step: f32,
    bias: f32,
    modulus: usize,
    shift: usize,
}

fn sample(n: usize, ramp: Ramp) -> Vec<f32> {
    let Ramp {
        step,
        bias,
        modulus,
        shift,
    } = ramp;

    let mut values: Vec<f32> = (0..n)
        .map(|index| (index % modulus) as f32 * step + bias)
        .collect();

    if n > 16 {
        let specials = [
            f32::NAN,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            1.0,
            -1.0,
            2.0,
        ];

        for index in 0..specials.len() {
            values[index] = specials[(index + shift) % specials.len()];
        }
    }

    values
}

fn chain(runtime: &Runtime, n: usize) -> (Vec<u32>, Vec<crate::kernel::SelectedPath>) {
    let values = runtime.enter(|| {
        let (x, y, z) = operands(n);
        let output = x
            .add(&y)
            .unwrap()
            .mul(&z)
            .unwrap()
            .sub(&y)
            .unwrap()
            .neg()
            .unwrap()
            .relu()
            .unwrap();

        let output = if runtime.catalog().fusion && n >= 1024 {
            let artifact = output.executable().unwrap();
            let nodes = &artifact.plan().tiled.as_ref().unwrap().nodes;
            assert!(!nodes[0].paired && nodes[0].kernel != nodes[1].kernel);
            artifact.run(runtime, &[&x, &y, &z]).unwrap().remove(0)
        } else {
            output
        };

        bits(&output)
    });

    (values, runtime.selected_paths())
}

#[test]
fn fused_arithmetic_activation_bits_and_real_tiles() {
    for n in [0, 1, 17, 1023, 1024, 1025, 65535, 65536, 65537, 262145] {
        let baseline = chain(&runtime(false, 1, CpuFeatures::none()), n).0;

        for workers in [1, 2, 4] {
            for features in [CpuFeatures::none(), CpuFeatures::detect()] {
                let (actual, paths) = chain(&runtime(true, workers, features), n);
                assert_eq!(actual, baseline, "n={n}, workers={workers}");

                if n >= 1024 {
                    assert_eq!(paths.len(), 1);
                    assert_eq!(paths[0].name, "interpreted_tile");
                    assert_eq!(paths[0].tile_m(), 5);
                    assert!(matches!(paths[0].tile_n(), 512 | 1024));
                }

                if n == 1025 && workers == 1 {
                    let plain = &runtime(false, 1, features);
                    let fused = &runtime(true, 1, features);

                    for product_on_left in [true, false] {
                        let expected = plain.enter(|| {
                            let (x, y, z) = operands(n);
                            let output = if product_on_left {
                                z.mul(&x.add(&y).unwrap()).unwrap()
                            } else {
                                x.add(&y).unwrap().mul(&x).unwrap()
                            };
                            bits(&output)
                        });

                        fused.enter(|| {
                            let (x, y, z) = operands(n);
                            let output = if product_on_left {
                                z.mul(&x.add(&y).unwrap()).unwrap()
                            } else {
                                x.add(&y).unwrap().mul(&x).unwrap()
                            };

                            let artifact = output.executable().unwrap();
                            let schedule = artifact.plan().tiled.as_ref().unwrap();

                            assert!(!schedule.nodes[0].paired);
                            assert_ne!(schedule.nodes[0].kernel, schedule.nodes[1].kernel);
                            assert_eq!(schedule.scratch_slots, 1);

                            let inputs: [&Tensor; 3] = [&x, &y, &z];
                            let bound = if product_on_left { 3 } else { 2 };
                            let ran = artifact.run(fused, &inputs[..bound]).unwrap().remove(0);

                            assert_eq!(bits(&ran), expected);
                        });
                    }
                }
            }
        }
    }
}

fn operands(n: usize) -> (Tensor, Tensor, Tensor) {
    (
        Tensor::from_slice(&sample(
            n,
            Ramp {
                step: 0.125,
                bias: -0.5,
                modulus: 13,
                shift: 0,
            },
        ))
        .unwrap(),
        Tensor::from_slice(&sample(
            n,
            Ramp {
                step: 0.25,
                bias: -0.75,
                modulus: 7,
                shift: 3,
            },
        ))
        .unwrap(),
        Tensor::from_slice(&sample(
            n,
            Ramp {
                step: 0.5,
                bias: 0.5,
                modulus: 5,
                shift: 5,
            },
        ))
        .unwrap(),
    )
}

#[test]
fn explicit_observers_repeated_edges_views_and_saved_values_are_boundaries() {
    let runtime = runtime(true, 2, CpuFeatures::detect());
    runtime.enter(|| {
        let x = Tensor::ones(&[262145]).unwrap();
        let y = Tensor::ones(&[262145]).unwrap();
        let intermediate = x.add(&y).unwrap();
        let clone = intermediate.clone();
        let output = intermediate.mul(&y).unwrap();
        output.eval().unwrap();

        assert!(
            !runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "interpreted_tile")
        );
        assert_eq!(clone.to_vec::<f32>().unwrap(), vec![2.0; 262145]);

        runtime.clear_selected_paths();
        let intermediate = x.add(&y).unwrap();
        let weak = Rc::downgrade(intermediate.value());
        let output = intermediate.mul(&y).unwrap();
        drop(intermediate);
        output.eval().unwrap();

        assert!(
            weak.upgrade().is_none(),
            "elided intermediate has no storage owner"
        );
        assert_eq!(runtime.selected_paths().len(), 1);

        runtime.clear_selected_paths();
        let intermediate = x.add(&y).unwrap();
        let output = intermediate.mul(&intermediate).unwrap();
        drop(intermediate);
        output.eval().unwrap();

        assert!(
            !runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "interpreted_tile")
        );

        runtime.clear_selected_paths();
        let intermediate = x.add(&y).unwrap();
        let view = intermediate.reshape(&[5, 52429]).unwrap();
        let output = intermediate.neg().unwrap();
        drop(intermediate);
        output.eval().unwrap();

        assert_eq!(view.to_vec::<f32>().unwrap(), vec![2.0; 262145]);

        let x = x.requires_grad(true).unwrap();
        let saved = x.add(&y).unwrap();
        let weak = Rc::downgrade(saved.value());
        let output = saved.square().unwrap().neg().unwrap();
        drop(saved);
        output.eval().unwrap();

        assert!(weak.upgrade().is_some_and(|value| value.is_ready()));

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::ones(&[262145]).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            x.grad().unwrap().to_vec::<f32>().unwrap(),
            vec![-4.0; 262145]
        );
    });
}

/// `reciprocal(values) / divisor` with a zero at `producer` (the reciprocal's operand) and at
/// `consumer` (the divisor): both are IEEE infinities now, so the
/// results of every schedule are compared bit for bit instead of the failure each used to
/// report.
fn quotients(fusion: bool, workers: u32, (producer, consumer): (usize, usize)) -> Vec<u32> {
    let runtime = runtime(fusion, workers, CpuFeatures::detect());
    runtime.enter(|| {
        let mut values = vec![1.0f32; 262145];
        values[producer] = 0.0;
        let mut divisor = vec![1.0f32; values.len()];
        divisor[consumer] = 0.0;

        let x = Tensor::from_slice(&values).unwrap();
        let divisor = Tensor::from_slice(&divisor).unwrap();
        let output = x.reciprocal().unwrap().div(&divisor).unwrap();

        let first = bits(&output);
        assert_eq!(bits(&output), first, "no replay");

        if fusion {
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "interpreted_tile")
            );
        }

        first
    })
}

#[test]
fn zero_operands_of_a_producer_and_a_consumer_give_the_same_infinities_across_tiles_and_ranks() {
    for (producer, consumer) in [(1025, 0), (262144, 1024), (65537, 65536), (0, 262144)] {
        let expected = quotients(false, 1, (producer, consumer));

        assert_eq!(f32::from_bits(expected[producer]), f32::INFINITY);
        assert_eq!(f32::from_bits(expected[consumer]), f32::INFINITY);
        assert_eq!(
            expected
                .iter()
                .filter(|bits| f32::from_bits(**bits) != 1.0)
                .count(),
            2
        );

        for workers in [1, 2, 4] {
            assert_eq!(quotients(true, workers, (producer, consumer)), expected);
        }
    }
}

#[test]
fn retained_schedule_rebinds_and_seeded_source_vjp_is_exact() {
    let runtime = runtime(true, 2, CpuFeatures::detect());
    runtime.enter(|| {
        let x = Tensor::ones(&[1025]).unwrap();
        let y = Tensor::ones(&[1025]).unwrap();
        let output = x.add(&y).unwrap().neg().unwrap().neg().unwrap();

        let executable = output.executable().unwrap();
        assert_eq!(executable.plan().operation_count(), 3);
        assert!(executable.plan().tiled_configurations().len() >= 2);
        assert!(executable.plan().tiled.as_ref().unwrap().nodes[1].paired);

        let fresh = executable.run(&runtime, &[&x, &y]).unwrap();
        assert_eq!(bits(&fresh[0]), vec![2.0f32.to_bits(); 1025]);

        drop(output);

        let x = x.requires_grad(true).unwrap();
        let y = y.requires_grad(true).unwrap();
        let seed =
            Tensor::from_iter((0..1025).map(|index| (index % 5) as f32 - 2.0), &[1025]).unwrap();

        let output = executable.run(&runtime, &[&x, &y]).unwrap().remove(0);
        output
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                retain: false,
            })
            .unwrap();

        assert_eq!(bits(&x.grad().unwrap()), bits(&seed));
        assert_eq!(bits(&y.grad().unwrap()), bits(&seed));
    });
}

#[test]
fn caller_only_and_unsupported_layout_complete_the_expression() {
    let runtime = Runtime::builder()
        .fusion(true)
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(4)
                .with_threading(CpuThreading::CallerOnly),
        )
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let x = Tensor::ones(&[33, 35]).unwrap().transpose(0, 1).unwrap();
        let result = x.add(&x).unwrap().mul(&x).unwrap().neg().unwrap();

        assert_eq!(result.to_vec::<f32>().unwrap(), vec![-2.0; 1155]);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.workers() == 1)
        );
    });
}

#[test]
fn external_total_domain_values_are_not_changed_by_discovery() {
    // `reciprocal(0)` and `log(0)` are infinities, so an external
    // consumer beside an internal producer gives the same values with and without fusion.
    for internal_on_left in [false, true] {
        let mut outputs = Vec::new();

        for fusion in [false, true] {
            let runtime = runtime(fusion, 2, CpuFeatures::detect());
            outputs.push(runtime.enter(|| {
                let x = Tensor::zeros(&[262145]).unwrap();
                let producer = x.reciprocal().unwrap().neg().unwrap();
                let external = x.log().unwrap();
                let output = if internal_on_left {
                    producer.add(&external)
                } else {
                    external.add(&producer)
                }
                .unwrap();

                drop(producer);
                drop(external);
                bits(&output)
            }));
        }

        assert_eq!(outputs[0], outputs[1]);
        assert!(
            outputs[0]
                .iter()
                .all(|bits| f32::from_bits(*bits) == f32::NEG_INFINITY)
        );
    }
}

#[test]
fn unsupported_middle_matmul_and_deep_discovery_preserve_complete_work() {
    let runtime = runtime(true, 2, CpuFeatures::detect());
    runtime.enter(|| {
        let x = Tensor::ones(&[32, 32]).unwrap();
        let middle = x.neg().unwrap().neg().unwrap().matmul(&x).unwrap();
        let output = middle.neg().unwrap().neg().unwrap();

        let artifact = output.executable().unwrap();
        assert_eq!(artifact.plan().operation_count(), 2);
        assert!(runtime.selected_paths().is_empty());

        let replay = artifact.run(&runtime, &[&middle]).unwrap();
        assert_eq!(replay[0].to_vec::<f32>().unwrap(), vec![32.0; 1024]);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "interpreted_tile")
        );
        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name.starts_with("matmul"))
        );

        runtime.clear_selected_paths();
        assert_eq!(output.to_vec::<f32>().unwrap(), vec![32.0; 1024]);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "interpreted_tile")
        );

        runtime.clear_selected_paths();
        let mut value = x;
        for _ in 0..1025 {
            value = value.neg().unwrap();
        }

        assert!(
            !runtime.selected_paths().is_empty(),
            "forward admission cuts long unobserved chains"
        );

        runtime.clear_selected_paths();
        let artifact = value.executable().unwrap();
        assert!(artifact.plan().operation_count() <= 64);
        assert!(
            runtime.selected_paths().is_empty(),
            "bounded metadata capture is lazy"
        );
        assert_eq!(value.to_vec::<f32>().unwrap(), vec![-1.0; 1024]);
    });
}

#[test]
fn interior_pairs_always_use_disjoint_block_slots() {
    for workers in [1, 4] {
        for features in [CpuFeatures::none(), CpuFeatures::detect()] {
            let runtime = runtime(true, workers, features);
            runtime.enter(|| {
                let x =
                    Tensor::from_iter((0..1025).map(|index| (index % 7) as f32 * 0.25), &[1025])
                        .unwrap();
                let y = Tensor::ones(&[1025]).unwrap();
                let output = x
                    .add(&y)
                    .unwrap()
                    .neg()
                    .unwrap()
                    .neg()
                    .unwrap()
                    .mul(&y)
                    .unwrap();

                let executable = output.executable().unwrap();
                assert_eq!(executable.plan().operation_count(), 4);
                let output = executable.run(&runtime, &[&x, &y]).unwrap().remove(0);

                assert_eq!(
                    output.to_vec::<f32>().unwrap(),
                    (0..1025)
                        .map(|index| (index % 7) as f32 * 0.25 + 1.0)
                        .collect::<Vec<_>>()
                );
            });
        }
    }
}

mod bounds;

mod numerics;
