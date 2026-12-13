//! Fused Adam and momentum updates against independently advanced unfused state.

use train_station::plan::Fusion;
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, no_grad};
use train_station_validation::developer::optimizer::{
    Optimizer, OptimizerKind, OptimizerProvider, definition as optimizer_definition,
};

use super::{bits, definition, runtime, runtime_builder};

fn assert_matches_source(fusion: &Fusion, runtime: &Runtime, inputs: &[Tensor]) -> Vec<Tensor> {
    let before: Vec<_> = inputs.iter().map(bits).collect();
    let gradients: Vec<_> = inputs.iter().map(gradient_bits).collect();
    let references: Vec<_> = inputs.iter().collect();

    runtime.clear_selected_paths();
    let actual = fusion.apply(runtime, &references).unwrap();

    assert_eq!(runtime.selected_paths().len(), 1);
    assert_eq!(runtime.selected_paths()[0].name, "example_optimizer_packed");
    assert_eq!(inputs.iter().map(bits).collect::<Vec<_>>(), before);
    assert_eq!(
        inputs.iter().map(gradient_bits).collect::<Vec<_>>(),
        gradients
    );

    let source = fusion.apply_unfused(runtime, &references).unwrap();
    assert_eq!(inputs.iter().map(bits).collect::<Vec<_>>(), before);
    assert_eq!(
        inputs.iter().map(gradient_bits).collect::<Vec<_>>(),
        gradients
    );

    assert_eq!(actual.len(), source.len());
    for (actual, source) in actual.iter().zip(&source) {
        assert_eq!(bits(actual), bits(source));
    }

    assert_fresh_outputs(&actual, inputs);
    assert_fresh_outputs(&source, inputs);

    actual
}

fn gradient_bits(tensor: &Tensor) -> Option<Vec<u32>> {
    tensor.grad().as_ref().map(bits)
}

fn assert_fresh_outputs(outputs: &[Tensor], inputs: &[Tensor]) {
    for (index, output) in outputs.iter().enumerate() {
        let read = output.host_read::<f32>().unwrap();
        let slice = read.as_slice();
        let start = slice.as_ptr() as usize;
        let end = start + std::mem::size_of_val(slice);

        for other in inputs.iter().chain(&outputs[..index]) {
            let read = other.host_read::<f32>().unwrap();
            let slice = read.as_slice();
            let other_start = slice.as_ptr() as usize;
            let other_end = other_start + std::mem::size_of_val(slice);

            assert!(slice.is_empty() || start == end || end <= other_start || other_end <= start);
        }
    }
}

fn assert_late_shape_failure(fusion: &Fusion, runtime: &Runtime, inputs: &[Tensor]) {
    let before: Vec<_> = inputs.iter().map(bits).collect();
    let gradients: Vec<_> = inputs.iter().map(gradient_bits).collect();
    let references: Vec<_> = inputs.iter().collect();

    for unfused in [false, true] {
        runtime.clear_selected_paths();
        let error = if unfused {
            fusion.apply_unfused(runtime, &references)
        } else {
            fusion.apply(runtime, &references)
        }
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Shape);
        assert_eq!(error.message(), "shared runtime dimension mismatch");
        assert!(runtime.selected_paths().is_empty());
        assert_eq!(inputs.iter().map(bits).collect::<Vec<_>>(), before);
        assert_eq!(
            inputs.iter().map(gradient_bits).collect::<Vec<_>>(),
            gradients
        );
    }
}

fn assert_late_failure_and_recovery(
    fusion: &Fusion,
    runtime: &Runtime,
    (kind, inputs): (OptimizerKind, &[Tensor]),
) {
    let coefficient_start = inputs.len() - kind.coefficients();
    // Read-only parameter, gradient and state operands may share backing.

    let mut aliased = inputs.to_vec();
    for group in aliased[..coefficient_start].chunks_exact_mut(kind.state_inputs()) {
        group[2] = group[1].clone();
    }
    aliased[kind.state_inputs() - 1] = aliased[0].clone();

    let previous = assert_matches_source(fusion, runtime, &aliased);
    let previous_bits: Vec<_> = previous.iter().map(bits).collect();

    // The final parameter binds a dimension different from its earlier state inputs.
    let last_state = coefficient_start - 1;
    let valid_state = aliased[last_state].clone();
    aliased[last_state] = Tensor::from_slice(&[0.0f32; 4]).unwrap();
    assert_late_shape_failure(fusion, runtime, &aliased);
    assert_eq!(previous.iter().map(bits).collect::<Vec<_>>(), previous_bits);
    aliased[last_state] = valid_state;
    let recovered = assert_matches_source(fusion, runtime, &aliased);
    assert_eq!(
        recovered.iter().map(bits).collect::<Vec<_>>(),
        previous_bits
    );
    assert_eq!(previous.iter().map(bits).collect::<Vec<_>>(), previous_bits);
}

fn assert_momentum_nan_words(fusion: &Fusion, runtime: &Runtime, inputs: &mut [Tensor]) {
    let coefficient_start = inputs.len() - OptimizerKind::Momentum.coefficients();

    for (coefficient, state, gradient, expected) in [
        (0x7f801357, 0xff805678, 0x00000000, 0x7fc01357),
        (0x3f800000, 0xff805678, 0x7f801357, 0xffc05678),
        (0x00000000, 0x7f800000, 0x00000000, 0xffc00000),
    ] {
        inputs[coefficient_start] = Tensor::from_iter([f32::from_bits(coefficient)], &[]).unwrap();
        inputs[coefficient_start - 2] = Tensor::from_slice(&[f32::from_bits(gradient); 5]).unwrap();
        inputs[coefficient_start - 1] = Tensor::from_slice(&[f32::from_bits(state); 5]).unwrap();

        let actual = assert_matches_source(fusion, runtime, inputs);
        assert_eq!(bits(actual.last().unwrap()), [expected; 5]);
    }
}

fn fresh_tensor(input: &Tensor) -> Tensor {
    Tensor::from_iter(input.to_vec::<f32>().unwrap(), input.shape()).unwrap()
}

fn next_inputs(optimizer: Optimizer, inputs: &[Tensor], outputs: &[Tensor]) -> Vec<Tensor> {
    let input_width = optimizer.kind.state_inputs();
    let output_width = optimizer.kind.state_outputs();
    assert_eq!(outputs.len(), optimizer.parameters * output_width);

    let mut next = Vec::with_capacity(inputs.len());
    for parameter in 0..optimizer.parameters {
        let group = &outputs[parameter * output_width..(parameter + 1) * output_width];
        next.push(group[0].clone());
        next.push(fresh_tensor(&inputs[parameter * input_width + 1]));
        next.extend(group[1..].iter().cloned());
    }
    next.extend(
        inputs[optimizer.parameters * input_width..]
            .iter()
            .map(fresh_tensor),
    );

    // The old inputs are still live, so allocator reuse cannot conceal a stale binding.
    for (previous, next) in inputs.iter().zip(&next) {
        if previous.numel() != 0 {
            assert_ne!(
                previous.host_read::<f32>().unwrap().as_slice().as_ptr(),
                next.host_read::<f32>().unwrap().as_slice().as_ptr(),
            );
        }
    }

    next
}

#[test]
fn adam_and_momentum_many_parameters_rebind_bitwise_to_the_unfused_update() {
    for kind in [OptimizerKind::Momentum, OptimizerKind::Adam] {
        let optimizer = Optimizer {
            kind,
            parameters: 32,
        };

        let runtime = runtime_builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .install(OptimizerProvider(optimizer))
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let fusion = optimizer_definition(&runtime, optimizer).unwrap();

            let mut inputs = Vec::new();
            for parameter in 0..optimizer.parameters {
                let n = parameter % 9;
                for state in 0..kind.state_inputs() {
                    inputs.push(
                        Tensor::from_iter(
                            (0..n).map(|i| 0.25f32 + (i + state) as f32 * 0.125),
                            &[n],
                        )
                        .unwrap(),
                    );
                }
            }

            let coefficients: &[f32] = if kind == OptimizerKind::Adam {
                &[0.875, 0.9375, 0.125, 0.0625, 0.015625, 0.0001, 0.5, 0.25]
            } else {
                &[0.875, 0.015625]
            };

            for value in coefficients {
                inputs.push(Tensor::from_iter([*value], &[]).unwrap());
            }

            let mut source_inputs: Vec<_> = inputs.iter().map(fresh_tensor).collect();

            for _ in 0..3 {
                let refs: Vec<_> = inputs.iter().collect();
                runtime.clear_selected_paths();
                let fused = fusion.apply(&runtime, &refs).unwrap();
                assert_eq!(runtime.selected_paths().len(), 1);
                assert_eq!(runtime.selected_paths()[0].name, "example_optimizer_packed");
                let source_refs: Vec<_> = source_inputs.iter().collect();
                let unfused = fusion.apply_unfused(&runtime, &source_refs).unwrap();

                assert_eq!(fused.len(), optimizer.parameters * kind.state_outputs());
                assert_eq!(fused.len(), unfused.len());

                for (fused, unfused) in fused.iter().zip(&unfused) {
                    assert_eq!(bits(fused), bits(unfused));
                }

                inputs = next_inputs(optimizer, &inputs, &fused);
                source_inputs = next_inputs(optimizer, &source_inputs, &unfused);
            }

            if kind == OptimizerKind::Adam {
                let last = inputs.len() - 1;
                for (coefficient, original) in [(last - 1, 0.5f32), (last, 0.25)] {
                    for value in [0.0f32, -0.0] {
                        inputs[coefficient] = Tensor::from_iter([value], &[]).unwrap();
                        assert_matches_source(&fusion, &runtime, &inputs);
                    }
                    inputs[coefficient] = Tensor::from_iter([original], &[]).unwrap();
                }
            }
        });
    }
}

#[test]
fn packed_special_values_and_late_parameter_failure_preserve_source() {
    add_mul_special_values();
    optimizer_special_values();
}

fn add_mul_special_values() {
    let runtime = runtime();
    runtime.enter(|| {
        let fusion = definition(&runtime, 1, false).unwrap();

        let population = [
            -0.0f32,
            0.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc01234),
            f32::from_bits(0xffc05678),
            1.0,
            -2.0,
        ];

        for n in [0, 1, 3, 4, 5, 8, 9] {
            let x = Tensor::from_slice(&population[..n]).unwrap();
            let y = Tensor::from_iter(population[..n].iter().rev().copied(), &[n]).unwrap();
            let z = Tensor::from_iter(std::iter::repeat_n(-0.0f32, n), &[n]).unwrap();

            assert_eq!(
                bits(&fusion.apply(&runtime, &[&x, &y, &z]).unwrap()[0]),
                bits(&fusion.apply_unfused(&runtime, &[&x, &y, &z]).unwrap()[0])
            );
        }
    });
}

fn optimizer_special_values() {
    for kind in [OptimizerKind::Momentum, OptimizerKind::Adam] {
        let optimizer = Optimizer {
            kind,
            parameters: 3,
        };

        let runtime = runtime_builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .install(OptimizerProvider(optimizer))
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let fusion = optimizer_definition(&runtime, optimizer).unwrap();

            let mut inputs = Vec::new();
            for parameter in 0..3 {
                let n = parameter + 3;
                for state in 0..kind.state_inputs() {
                    let values = [
                        -0.0f32,
                        0.0,
                        f32::INFINITY,
                        f32::from_bits(if state == 1 { 0xffc05678 } else { 0x7fc01234 }),
                        2.0,
                    ];
                    inputs.push(
                        Tensor::from_iter(
                            values[..n]
                                .iter()
                                .map(|&value| if state == 3 { value.abs() } else { value }),
                            &[n],
                        )
                        .unwrap(),
                    );
                }
            }

            let coefficients: &[f32] = if kind == OptimizerKind::Adam {
                &[0.875, 0.9375, 0.125, 0.0625, 0.015625, 0.0001, 0.5, 0.25]
            } else {
                &[0.875, 0.015625]
            };

            for value in coefficients {
                inputs.push(Tensor::from_iter([*value], &[]).unwrap());
            }

            let coefficient_start = kind.state_inputs() * optimizer.parameters;
            for group in inputs[..coefficient_start].chunks_exact_mut(kind.state_inputs()) {
                group[0] = group[0].clone().requires_grad(true).unwrap();
                group[0].set_grad(Some(group[1].clone())).unwrap();
                group[1] = group[0].grad().unwrap();
            }

            let _guard = no_grad();
            assert_matches_source(&fusion, &runtime, &inputs);

            for (coefficient, original) in coefficients.iter().copied().enumerate() {
                inputs[coefficient_start + coefficient] =
                    Tensor::from_iter([f32::from_bits(0x7f801357)], &[]).unwrap();
                assert_matches_source(&fusion, &runtime, &inputs);
                inputs[coefficient_start + coefficient] =
                    Tensor::from_iter([original], &[]).unwrap();
            }

            if kind == OptimizerKind::Adam {
                let last_state = kind.state_inputs() * optimizer.parameters - 1;
                inputs[last_state] = Tensor::from_slice(&[-100.0f32; 5]).unwrap();
                // Finite gradient makes the last group's variance strictly negative.
                inputs[last_state - 2] = Tensor::from_slice(&[0.0f32; 5]).unwrap();

                let actual = assert_matches_source(&fusion, &runtime, &inputs);
                assert!(
                    actual[(optimizer.parameters - 1) * kind.state_outputs()]
                        .to_vec::<f32>()
                        .unwrap()
                        .iter()
                        .all(|value| value.is_nan())
                );

                inputs[last_state] = Tensor::from_slice(&[0.0f32; 5]).unwrap();
                inputs[coefficient_start + 5] = Tensor::from_iter([0.0f32], &[]).unwrap();
                assert_matches_source(&fusion, &runtime, &inputs);
            } else {
                assert_momentum_nan_words(&fusion, &runtime, &mut inputs);
            }

            assert_late_failure_and_recovery(&fusion, &runtime, (kind, &inputs));
        });
    }
}
