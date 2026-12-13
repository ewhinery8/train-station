use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::{OPCODE, Recipe, apply, coefficients, request, shape};

mod packet_oracle;
use crate::Fixture;
use crate::contract::GraphWords;
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
use crate::developer::optimizer::{
    Optimizer, OptimizerKind, OptimizerProvider, definition, leaves,
};
use crate::worker::EncodedTensor;

fn runtime(optimizer: Option<Optimizer>) -> Runtime {
    let builder = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .dispatch_trace_limit(4096)
        .install(BuiltinCpuProvider)
        .unwrap();

    let builder = if let Some(optimizer) = optimizer {
        builder.install(OptimizerProvider(optimizer)).unwrap()
    } else {
        builder
    };
    builder.build().unwrap()
}

fn run(variant: u32, control: u32) -> Vec<i64> {
    let request = request(variant, control).unwrap();
    let words = GraphWords::decode(request.attributes()).unwrap();
    let recipe = Recipe::decode(&words).unwrap();
    let runtime = runtime((variant == 2).then(|| recipe.optimizer()));

    runtime.enter(|| {
        let inputs = Fixture::decode(request.fixture())
            .unwrap()
            .import()
            .unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| input.to_vec::<f32>().unwrap())
            .collect();
        let packet = apply(&inputs, &words).unwrap().to_vec::<i64>().unwrap();

        for (input, before) in inputs.iter().zip(before) {
            assert_eq!(input.to_vec::<f32>().unwrap(), before);
        }

        if variant == 2 {
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "example_optimizer_packed")
            );
        }

        packet
    })
}

fn decode_tensor(packet: &[i64], at: &mut usize) -> (Vec<u64>, Vec<f32>) {
    let rank = packet[*at] as usize;
    *at += 1;
    let shape = packet[*at..*at + rank]
        .iter()
        .map(|&extent| extent as u64)
        .collect();
    *at += rank;
    let count = packet[*at] as usize;
    *at += 1;
    let values = packet[*at..*at + count]
        .iter()
        .map(|&word| f32::from_bits(word as u32))
        .collect();
    *at += count;
    (shape, values)
}

fn encoded(shape: &[u64], values: &[f32]) -> EncodedTensor {
    EncodedTensor::new(
        shape.to_vec(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

fn independent_accuracy(packet: &[i64], variant: u32, control: u32) {
    assert_eq!(
        &packet[..5],
        [1, i64::from(variant), i64::from(control), 4, 12]
    );

    let source = request(0, control).unwrap();
    let fixture = Fixture::decode(source.fixture()).unwrap();
    let values: Vec<Vec<f64>> = fixture
        .bases()
        .iter()
        .map(|base| {
            base.bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f64::from(f32::from_le_bytes(*word)))
                .collect()
        })
        .collect();

    let mut parameters = values[..12].to_vec();
    let mut first: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();
    let mut second = first.clone();
    let mut at = 5;

    for update in 0..4 {
        let coefficients = coefficients(update as u64 + 1).map(f64::from);
        for parameter in 0..12 {
            let present = control & 1 == 0 || parameter != 11;
            assert_eq!(packet[at], if present { update as i64 + 1 } else { 0 });
            assert_eq!(packet[at + 1], i64::from(present));
            at += 2;

            if present {
                for index in 0..parameters[parameter].len() {
                    let gradient = values[12 + 12 * update + parameter][index];
                    first[parameter][index] =
                        coefficients[0] * first[parameter][index] + coefficients[2] * gradient;
                    second[parameter][index] = coefficients[1] * second[parameter][index]
                        + coefficients[3] * gradient * gradient;
                    let denominator =
                        second[parameter][index].sqrt() / coefficients[6] + coefficients[5];
                    parameters[parameter][index] = parameters[parameter][index] * coefficients[4]
                        - (first[parameter][index] / denominator) * coefficients[7];
                }
            }

            let expected = [
                &parameters[parameter],
                &first[parameter],
                &second[parameter],
            ];
            for (ordinal, expected) in expected.into_iter().enumerate() {
                let (observed_shape, observed) = decode_tensor(packet, &mut at);
                let expected_shape: Vec<_> = shape(parameter)
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect();
                assert_eq!(
                    observed_shape, expected_shape,
                    "update={update} parameter={parameter} state={ordinal}"
                );
                let expected: Vec<_> = expected.iter().map(|&value| value as f32).collect();
                let comparison = compare_values(
                    &[encoded(&observed_shape, &observed)],
                    &[encoded(&observed_shape, &expected)],
                    ComparisonPolicy::F32,
                );

                assert_eq!(
                    comparison.status(),
                    CheckStatus::Pass,
                    "update={update} parameter={parameter} state={ordinal}: {:?}",
                    comparison.metrics()
                );

                if ordinal == 0 && present {
                    let (gradient_shape, gradient) = decode_tensor(packet, &mut at);
                    assert_eq!(gradient_shape, expected_shape);
                    let expected: Vec<_> = values[12 + 12 * update + parameter]
                        .iter()
                        .map(|&value| value as f32)
                        .collect();
                    assert_eq!(
                        gradient
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    assert_eq!(at, packet.len());
}

#[test]
fn four_updates_preserve_absent_zero_state_and_exact_packed_rounding() {
    for control in 0..4 {
        let separate = run(0, control);
        let inplace = run(1, control);
        let packed = run(2, control);
        assert_eq!(
            separate[2..],
            packed[2..],
            "packed update changed AdamW rounding, control={control}"
        );

        for (variant, packet) in [&separate, &inplace, &packed].into_iter().enumerate() {
            independent_accuracy(packet, variant as u32, control);
        }

        assert_eq!(
            run(2, control),
            packed,
            "fresh invocation must not retain previous optimizer state"
        );
    }
}

#[test]
fn adamw_lowering_preserves_scalar_simd_tails_and_fresh_state_binding() {
    let optimizer = Optimizer {
        kind: OptimizerKind::AdamW,
        parameters: 1,
    };
    let runtime = runtime(Some(optimizer));
    runtime.enter(|| {
        let fusion = definition(&runtime, optimizer).unwrap();

        for count in [0, 1, 2, 3, 4, 5, 9, 17] {
            let mut inputs: Vec<_> = leaves(optimizer, count)
                .into_iter()
                .map(|(shape, values)| Tensor::from_iter(values, &shape).unwrap())
                .collect();
            for _ in 0..2 {
                let references: Vec<_> = inputs.iter().collect();
                let actual = fusion.apply(&runtime, &references).unwrap();
                let expected = fusion.apply_unfused(&runtime, &references).unwrap();

                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(
                        actual
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                }

                inputs[0] = actual[0].clone();
                inputs[2] = actual[1].clone();
                inputs[3] = actual[2].clone();
            }
        }
    });
}

#[test]
fn adamw_ieee_source_and_lowering_publish_negative_root_and_zero_divisor_results() {
    let optimizer = Optimizer {
        kind: OptimizerKind::AdamW,
        parameters: 1,
    };
    let runtime = runtime(Some(optimizer));
    runtime.enter(|| {
        let fusion = definition(&runtime, optimizer).unwrap();
        for divisor in [0.5f32, 0.0] {
            let mut inputs: Vec<_> = leaves(optimizer, 5)
                .into_iter()
                .map(|(shape, values)| Tensor::from_iter(values, &shape).unwrap())
                .collect();
            inputs[0] = Tensor::from_slice(&[-0.0f32, 0.0, 1.0, f32::INFINITY, f32::NAN]).unwrap();
            inputs[1] = Tensor::from_slice(&[0.0f32, 1.0, -1.0, 0.0, 0.0]).unwrap();
            inputs[3] = Tensor::from_slice(&[-1.0f32, 0.0, 1.0, f32::INFINITY, f32::NAN]).unwrap();
            inputs[10] = Tensor::scalar(divisor).unwrap();

            let references: Vec<_> = inputs.iter().collect();
            let actual = fusion.apply(&runtime, &references).unwrap();
            let expected = fusion.apply_unfused(&runtime, &references).unwrap();

            for (actual, expected) in actual.iter().zip(&expected) {
                let actual = actual.to_vec::<f32>().unwrap();
                let expected = expected.to_vec::<f32>().unwrap();
                let comparison = compare_values(
                    &[encoded(&[5], &actual)],
                    &[encoded(&[5], &expected)],
                    ComparisonPolicy::F32_IEEE,
                );
                assert_eq!(comparison.status(), CheckStatus::Pass);
                for (actual, expected) in actual.iter().zip(&expected) {
                    if !expected.is_nan() {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    });
}

#[test]
fn frozen_adamw_rejects_changed_schema_geometry_and_zero_control_bytes() {
    assert!(request(3, 0).is_err());
    assert!(request(0, 4).is_err());

    let request = request(0, 2).unwrap();
    let words = GraphWords::decode(request.attributes()).unwrap();
    let mut inputs = Fixture::decode(request.fixture())
        .unwrap()
        .import()
        .unwrap();
    assert!(apply(&inputs[..59], &words).is_err());
    inputs[22] = Tensor::from_iter(std::iter::repeat_n(0.25f32, 64), &[64]).unwrap();
    assert!(apply(&inputs, &words).is_err());
    let bytes: Vec<_> = [OPCODE, 2, 0, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(apply(&inputs, &GraphWords::decode(&bytes).unwrap()).is_err());
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_adamw_completes_four_updates_through_each_real_public_schedule() {
    use crate::worker::{ProtocolLimits, WorkerOutcome};

    for variant in 0..3 {
        for control in [0, 3] {
            let request = request(variant, control).unwrap();
            let result =
                crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();
            let WorkerOutcome::Outputs(outputs) = result else {
                panic!("missing native AdamW output: {result:?}");
            };

            let actual = run(variant, control);
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape(), [actual.len() as u64]);
            let (words, tail) = outputs[0].bytes().as_chunks::<8>();
            assert!(tail.is_empty(), "native packet has partial i64 word");
            let native: Vec<_> = words.iter().map(|word| i64::from_le_bytes(*word)).collect();
            let compared = packet_oracle::compare(&actual, &native, (variant, control));
            if let Err(reason) = compared {
                let directory = std::env::temp_dir();
                let stem = format!("adamw-v{variant}-c{control}");
                let candidate_path = directory.join(format!("{stem}-candidate.bin"));
                let native_path = directory.join(format!("{stem}-native.bin"));
                let bytes: Vec<_> = actual.iter().flat_map(|word| word.to_le_bytes()).collect();
                std::fs::write(&candidate_path, bytes).unwrap();
                std::fs::write(&native_path, outputs[0].bytes()).unwrap();
                panic!(
                    "{reason}; packets={} {}",
                    candidate_path.display(),
                    native_path.display()
                );
            }

            // The public lerp_ may contract on ATen CPU; both complete trajectories must
            // independently satisfy the existing F32 policy, including every intermediate.
            independent_accuracy(&actual, variant, control);
            independent_accuracy(&native, variant, control);
        }
    }
}

#[test]
fn adamw_lowering_preserves_canonical_nan_products() {
    let optimizer = Optimizer {
        kind: OptimizerKind::AdamW,
        parameters: 1,
    };
    let runtime = runtime(Some(optimizer));
    runtime.enter(|| {
        let fusion = definition(&runtime, optimizer).unwrap();
        for count in [1, 5] {
            let mut inputs: Vec<_> = leaves(optimizer, count)
                .into_iter()
                .map(|(shape, values)| Tensor::from_iter(values, &shape).unwrap())
                .collect();

            for (input, word) in [(1, 0x7f80_0123), (2, 0xff80_0456), (3, 0x7fc0_0789)] {
                inputs[input] =
                    Tensor::from_iter(std::iter::repeat_n(f32::from_bits(word), count), &[count])
                        .unwrap();
            }

            let references: Vec<_> = inputs.iter().collect();
            let actual = fusion.apply(&runtime, &references).unwrap();
            let expected = fusion.apply_unfused(&runtime, &references).unwrap();

            for (actual, expected) in actual.iter().zip(&expected) {
                let bits = |tensor: &Tensor| {
                    tensor
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(actual), bits(expected));
            }
        }
    });
}
