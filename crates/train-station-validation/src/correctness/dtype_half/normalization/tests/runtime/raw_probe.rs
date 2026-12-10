//! Full native normalization words bound to the exact fixture, seed and worker configuration.

mod positions;

use std::path::PathBuf;
use std::process::Command;

use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::normalization::{compare, scenarios};
use crate::correctness::dtype_half::{Scenario, encode};
use crate::correctness::oracle::{half_storage, typed_normalization};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, RunKind,
    WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn worker(role: WorkerRole, settings: WorkerSettings, capability: &str) -> IsolatedWorker {
    let variable = if role == WorkerRole::Candidate {
        "TRAIN_STATION_CANDIDATE"
    } else {
        "TRAIN_STATION_REFERENCE"
    };

    let path = PathBuf::from(std::env::var_os(variable).expect("assigned worker"));
    let config = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();

    let mut command = Command::new(path);
    command.env("ATEN_CPU_CAPABILITY", capability);
    let mut worker = IsolatedWorker::from_command(command, config).unwrap();
    worker.handshake(role).unwrap();
    worker
}

fn dense(scenario: &Scenario) -> Fixture {
    let mut bases = scenario.fixture.bases().to_vec();
    let mut tensors = scenario.fixture.tensors().to_vec();
    let input = &tensors[0];
    let logical = &half_storage::logical_operands(&scenario.fixture, scenario.brain)[0];
    let layout = train_station::Layout::from_shape(input.shape(), 2).unwrap();

    bases[0] = StorageBase::typed(
        input.base_id(),
        bases[0].dtype(),
        (
            input.shape().to_vec(),
            logical
                .values
                .iter()
                .flat_map(|&value| encode(value, scenario.brain).to_le_bytes())
                .collect(),
        ),
    );

    tensors[0] = FixtureTensor::new(
        input.name(),
        TensorLayout {
            shape: input.shape().to_vec(),
            byte_strides: layout.byte_strides().to_vec(),
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: input.base_id().to_string(),
            leaf_id: input.leaf_id().map(str::to_string),
            view_recipe: ViewRecipe::Identity,
        },
    );

    Fixture::new(bases, tensors)
}

fn expected(scenario: &Scenario, family: &str) -> Vec<EncodedTensor> {
    let operands = half_storage::logical_operands(&scenario.fixture, scenario.brain);

    let seed: Vec<_> = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect();

    let evaluated = if family == "layer_norm" {
        typed_normalization::evaluate_half_layer(
            &operands,
            (&scenario.attributes, &seed),
            scenario.brain,
        )
    } else {
        typed_normalization::evaluate(family, &operands, (&scenario.attributes, Some(&seed)), true)
    }
    .unwrap()
    .stored_gradients(&scenario.fixture, scenario.brain);

    let (_, gradients) = evaluated.midpoints();
    gradients
        .iter()
        .zip(scenario.fixture.bases())
        .map(|(values, base)| {
            EncodedTensor::new(
                base.shape().iter().map(|&extent| extent as u64).collect(),
                values
                    .iter()
                    .flat_map(|&value| encode(value, scenario.brain).to_le_bytes())
                    .collect(),
            )
        })
        .collect()
}

fn words(slots: &[GradSlot]) -> Vec<Option<(Vec<u64>, Vec<u16>)>> {
    slots
        .iter()
        .map(|slot| match slot {
            GradSlot::Unused => None,
            GradSlot::Defined(tensor) => Some((
                tensor.shape().to_vec(),
                tensor
                    .bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| u16::from_le_bytes(*word))
                    .collect(),
            )),
        })
        .collect()
}

fn statuses(family: &str, scenario: &Scenario, slots: &[GradSlot]) -> Vec<&'static str> {
    scenario
        .gradients
        .iter()
        .enumerate()
        .map(|(slot, _)| match slots.get(slot) {
            Some(GradSlot::Defined(value)) => {
                compare(family, scenario, std::slice::from_ref(value), Some(slot))
                    .status()
                    .as_str()
            }
            Some(GradSlot::Unused) => "unused",
            None => "missing",
        })
        .collect()
}

#[test]
#[ignore = "requires assigned isolated candidate/reference workers and source-matched native shim"]
#[allow(clippy::print_stdout)]
fn n10_raw_normalization_words_bind_saved_statistics_views_and_half_thread_buffers() {
    let mut checked = 0;
    let mut failures = Vec::new();
    for threads in [1, 4] {
        for capability in ["default", "avx2"] {
            let settings = WorkerSettings::new(
                threads,
                MathMode::Strict,
                crate::worker::ProtocolLimits::DEFAULT,
            );

            let mut candidate = worker(WorkerRole::Candidate, settings, capability);
            let mut native = worker(WorkerRole::Reference, settings, capability);

            for family in ["layer_norm", "rms_norm"] {
                for brain in [false, true] {
                    for mut scenario in scenarios(family, brain).into_iter().filter(|scenario| {
                        [
                            "rank_five",
                            "heap_rank",
                            "expanded_rank_five",
                            "expanded_heap_rank",
                        ]
                        .iter()
                        .any(|name| {
                            scenario.name
                                == format!("half_{}_{name}", if brain { "bf16" } else { "f16" })
                        })
                    }) {
                        let is_expanded = matches!(
                            scenario.fixture.tensors()[0].view_recipe(),
                            ViewRecipe::Expand { .. }
                        );

                        for variant in 0..if is_expanded { 2 } else { 1 } {
                            if variant == 1 {
                                scenario.fixture = dense(&scenario);
                                scenario.gradients = expected(&scenario, family);
                            }

                            let fixture = scenario.fixture.encode().unwrap();
                            let request = CaseRequest::new(
                                &scenario.name,
                                (family, "1.0.0"),
                                (scenario.attributes.clone(), fixture.clone()),
                            )
                            .with_run_kind(RunKind::Vjp)
                            .with_seed(EncodedTensor::new(
                                scenario.output.shape().to_vec(),
                                scenario
                                    .seed
                                    .iter()
                                    .flat_map(|value| value.to_le_bytes())
                                    .collect(),
                            ));

                            let WorkerOutcome::Checked { grads: actual, .. } =
                                candidate.execute(&request).unwrap()
                            else {
                                panic!("candidate VJP");
                            };
                            let WorkerOutcome::Checked {
                                grads: reference, ..
                            } = native.execute(&request).unwrap()
                            else {
                                panic!("native VJP");
                            };

                            let independent = expected(&scenario, family);
                            let candidate_statuses = statuses(family, &scenario, &actual);
                            let native_statuses = statuses(family, &scenario, &reference);

                            for (role, slots) in [("candidate", &actual), ("native", &reference)] {
                                let shapes_match = slots.len() == independent.len()
                                    && slots.iter().zip(&independent).all(|(slot, expected)| {
                                        matches!(slot, GradSlot::Defined(value)
                                            if value.shape() == expected.shape()
                                                && value.bytes().len() == expected.bytes().len())
                                    });
                                if !shapes_match {
                                    failures.push(format!(
                                        "{family}/{} variant{variant} threads{threads} {capability} {role} storage shapes",
                                        scenario.name
                                    ));
                                }
                            }

                            if candidate_statuses
                                .iter()
                                .any(|&status| status != CheckStatus::Pass.as_str())
                            {
                                failures.push(format!(
                                    "{family}/{} variant{variant} threads{threads} {capability} candidate {candidate_statuses:?}",
                                    scenario.name
                                ));
                            }

                            let expected_words = words(
                                &independent
                                    .into_iter()
                                    .map(GradSlot::Defined)
                                    .collect::<Vec<_>>(),
                            );

                            println!(
                                "N10_NORM_RAW family={family} scenario={} variant={} threads={threads} native_capability={capability} fixture={:02x?} attributes={:02x?} seed={:?} expected={expected_words:?} candidate={:?} native={:?} candidate_independent={candidate_statuses:?} native_independent={native_statuses:?}",
                                scenario.name,
                                if variant == 1 {
                                    "materialized_same_values"
                                } else {
                                    "recorded_view"
                                },
                                fixture,
                                scenario.attributes,
                                scenario
                                    .seed
                                    .iter()
                                    .map(|value| value.to_bits())
                                    .collect::<Vec<_>>(),
                                words(&actual),
                                words(&reference)
                            );

                            checked += 1;
                        }
                    }
                }
            }

            candidate.shutdown().unwrap();
            native.shutdown().unwrap();
        }
    }

    assert_eq!(checked, 96);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
