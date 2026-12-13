use train_station::runtime::{CpuExecutionOptions, CpuThreading, DeferralPolicy};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

use super::{OPCODE, apply};
use crate::contract::GraphWords;

fn words(values: &[u32]) -> GraphWords {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    GraphWords::decode(&bytes).unwrap()
}

fn input_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((17 * index + 101) % 251) as f32 / 1024.0 - 125.0 / 1024.0)
        .collect()
}

fn seed_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index % 7) as f32 - 3.0) / 8.0)
        .collect()
}

fn expected(mut values: Vec<f32>, length: u32) -> Vec<f32> {
    for stage in 0..length {
        for value in &mut values {
            *value = if stage % 2 == 0 {
                *value + 1.0 / 64.0
            } else {
                *value * (63.0 / 64.0)
            };
        }
    }
    values
}

fn expected_gradient(mut values: Vec<f32>, length: u32) -> Vec<f32> {
    for _ in 0..length / 2 {
        for value in &mut values {
            *value *= 63.0 / 64.0;
        }
    }
    values
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
    }
}

#[test]
fn frozen_chain_defers_all_stages_and_preserves_seeded_rounding() {
    for (fusion, policy) in [
        (false, DeferralPolicy::default()),
        (true, DeferralPolicy::default()),
        (false, DeferralPolicy::unbounded()),
        (true, DeferralPolicy::unbounded()),
    ] {
        let runtime = Runtime::builder()
            .fusion(fusion)
            .deferral_policy(policy)
            .cpu_execution(
                CpuExecutionOptions::new()
                    .with_threading(CpuThreading::CallerOnly)
                    .with_max_workers(1),
            )
            .dispatch_trace_limit(256)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            let _record = train_station::enable_grad();
            for count in [16, 65536] {
                for length in [1, 16, 64] {
                    let values = input_values(count);
                    let input = Tensor::from_slice(&values)
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();

                    runtime.clear_selected_paths();
                    let forced_before = runtime.deferral_diagnostics().forced_realizations();

                    let output =
                        apply(std::slice::from_ref(&input), &words(&[OPCODE, 1, length])).unwrap();

                    // The large 64-stage chain exceeds the shipped 16 MiB history bound.
                    let bounded =
                        policy == DeferralPolicy::default() && count == 65536 && length == 64;
                    assert_eq!(runtime.selected_paths().is_empty(), !bounded);
                    assert_eq!(
                        runtime.deferral_diagnostics().forced_realizations() - forced_before,
                        usize::from(bounded),
                    );

                    assert_bits(
                        &output.to_vec::<f32>().unwrap(),
                        &expected(values.clone(), length),
                    );
                    assert!(!runtime.selected_paths().is_empty());

                    let seeds = seed_values(count);
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(Tensor::from_slice(&seeds).unwrap())
                                .with_retain(false),
                        )
                        .unwrap();

                    assert_bits(
                        &input.grad().unwrap().to_vec::<f32>().unwrap(),
                        &expected_gradient(seeds, length),
                    );
                    assert_bits(&input.to_vec::<f32>().unwrap(), &values);
                }
            }
        });
    }
}

#[test]
fn frozen_untracked_chain_keeps_input_immutable() {
    let _guard = train_station::no_grad();
    let values = input_values(16);
    let input = Tensor::from_slice(&values).unwrap();

    let output = apply(std::slice::from_ref(&input), &words(&[OPCODE, 1, 16])).unwrap();

    assert!(!output.tracks_grad());
    assert_bits(
        &output.to_vec::<f32>().unwrap(),
        &expected(values.clone(), 16),
    );
    assert_bits(&input.to_vec::<f32>().unwrap(), &values);
}

#[test]
fn chain_rejects_changed_revision_length_geometry_and_arity() {
    let input = Tensor::from_slice(&input_values(16)).unwrap();
    for attributes in [
        vec![OPCODE, 1],
        vec![OPCODE, 2, 16],
        vec![OPCODE, 1, 0],
        vec![OPCODE, 1, 8],
        vec![OPCODE, 1, 65],
        vec![OPCODE, 1, 16, 2],
        vec![OPCODE, 1, 16, 0, 0],
    ] {
        assert!(apply(std::slice::from_ref(&input), &words(&attributes)).is_err());
    }

    for fusion in [0, 1] {
        let output = apply(
            std::slice::from_ref(&input),
            &words(&[OPCODE, 1, 16, fusion]),
        )
        .unwrap();
        assert_bits(
            &output.to_vec::<f32>().unwrap(),
            &expected(input_values(16), 16),
        );
    }

    let attributes = words(&[OPCODE, 1, 16]);
    assert!(apply(&[], &attributes).is_err());
    assert!(apply(&[input.clone(), input], &attributes).is_err());
    assert!(apply(&[Tensor::from_slice(&[1.0f32]).unwrap()], &attributes).is_err());
    assert!(apply(&[Tensor::from_slice(&[1.0f64; 16]).unwrap()], &attributes).is_err());
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn frozen_chain_native_recipe_completes_forward_and_signed_seed() {
    use crate::worker::{GradSlot, ProtocolLimits, WorkerOutcome};

    for length in [1, 16, 64] {
        let request = native_request(length);
        let result = crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();

        let WorkerOutcome::Checked { outputs, grads, .. } = result else {
            panic!("native chain did not publish completed forward and gradients: {result:?}");
        };

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape(), [16]);
        assert_eq!(
            outputs[0].bytes(),
            bytes(&expected(input_values(16), length))
        );

        let [GradSlot::Defined(gradient)] = grads.as_slice() else {
            panic!("native chain did not publish its demanded input gradient: {grads:?}");
        };
        assert_eq!(gradient.shape(), [16]);
        assert_eq!(
            gradient.bytes(),
            bytes(&expected_gradient(seed_values(16), length))
        );
    }
}

#[cfg(feature = "libtorch-reference")]
fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[cfg(feature = "libtorch-reference")]
fn native_request(length: u32) -> crate::worker::CaseRequest {
    use crate::worker::{CaseRequest, EncodedTensor, RunKind};
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let fixture = Fixture::new(
        vec![StorageBase::new("x", vec![16], bytes(&input_values(16)))],
        vec![FixtureTensor::new(
            "x",
            TensorLayout {
                shape: vec![16],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "x".into(),
                leaf_id: Some("x".into()),
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    CaseRequest::new(
        format!("workload-deferred-chain-{length}"),
        ("graph_probe", "1.0.0"),
        (
            [OPCODE, 1, length]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            fixture.encode().unwrap(),
        ),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(vec![16], bytes(&seed_values(16))))
}
