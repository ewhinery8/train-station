//! Untimed raw-word observations of equivalent native flash/math shape and layout routes.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::Fixture;
use crate::contract::AttentionWords;
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::dtype_half::{Scenario, encode};
use crate::correctness::oracle::{WideOperand, half_storage, typed_attention};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits,
    RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings, file_sha256,
};

fn worker(role: WorkerRole, capability: &str, threads: u32) -> IsolatedWorker {
    let variable = if role == WorkerRole::Candidate {
        "TRAIN_STATION_CANDIDATE"
    } else {
        "TRAIN_STATION_REFERENCE"
    };
    let path = PathBuf::from(std::env::var_os(variable).expect("assigned worker"));
    writeln!(
        std::io::stdout().lock(),
        "worker role={role:?} capability={capability} threads={threads} artifact={}",
        file_sha256(&path).unwrap()
    )
    .unwrap();

    let mut command = Command::new(path);
    command.env("ATEN_CPU_CAPABILITY", capability);
    let settings = WorkerSettings::new(threads, MathMode::Strict, ProtocolLimits::DEFAULT)
        .with_timeout_milliseconds(60_000);
    let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
    let mut worker = IsolatedWorker::from_command(command, configuration).unwrap();
    worker.handshake(role).unwrap();

    worker
}

fn packed(inputs: &[WideOperand], brain: bool) -> Fixture {
    let operands: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(slot, input)| {
            let bits: Vec<_> = input
                .values
                .iter()
                .map(|&value| encode(value, brain))
                .collect();
            Operand::half_bits(
                ["query", "key", "value"][slot],
                &input.shape,
                (
                    if brain { "bf16" } else { "f16" },
                    &bits,
                    input.values.clone(),
                ),
            )
            .tracked()
        })
        .collect();
    fixture(&operands).unwrap()
}

fn variants(scenario: &Scenario) -> Vec<(&'static str, Fixture, Vec<u8>)> {
    let mut dense = half_storage::logical_operands(&scenario.fixture, scenario.brain);
    for input in &mut dense {
        while input.shape.len() > 4 {
            assert_eq!(input.shape.remove(0), 1);
        }
    }

    let mut variants = vec![
        (
            "original",
            scenario.fixture.clone(),
            scenario.attributes.clone(),
        ),
        (
            "dense_rank_four",
            packed(&dense, scenario.brain),
            scenario.attributes.clone(),
        ),
    ];

    let mut math = dense.clone();
    for input in &mut math {
        input.shape.insert(0, 1);
    }
    variants.push((
        "math_rank_five",
        packed(&math, scenario.brain),
        scenario.attributes.clone(),
    ));

    let mut attributes = AttentionWords::decode(&scenario.attributes).unwrap();
    if attributes.0[0] & 4 != 0 {
        let heads = dense[0].shape[1];
        for input in &mut dense[1..3] {
            let own_heads = input.shape[1];
            let width = input.shape[2] * input.shape[3];
            let values: Vec<_> = (0..input.values.len() * heads / own_heads)
                .map(|index| {
                    let batch = index / (heads * width);
                    let head = index / width % heads / (heads / own_heads);
                    input.values[(batch * own_heads + head) * width + index % width]
                })
                .collect();
            input.shape[1] = heads;
            input.values = values;
        }
        attributes.0[0] &= !4;
        variants.push((
            "explicit_repeat_rank_four",
            packed(&dense, scenario.brain),
            attributes.encode(),
        ));

        for input in &mut dense {
            input.shape.insert(0, 1);
        }
        variants.push((
            "explicit_repeat_rank_five",
            packed(&dense, scenario.brain),
            attributes.encode(),
        ));
    }

    variants
}

fn raw_words(tensor: &EncodedTensor) -> Vec<u16> {
    tensor
        .bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| u16::from_le_bytes(bytes))
        .collect()
}

fn split(outcome: WorkerOutcome) -> (Vec<EncodedTensor>, Vec<GradSlot>) {
    match outcome {
        WorkerOutcome::Outputs(outputs) => (outputs, vec![]),
        WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
        other => panic!("attention probe outcome: {other:?}"),
    }
}

fn logical_gradients(fixture: &Fixture, gradients: &[GradSlot]) -> Vec<Vec<u16>> {
    fixture
        .tensors()
        .iter()
        .zip(gradients)
        .map(|(tensor, gradient)| {
            let GradSlot::Defined(gradient) = gradient else {
                panic!("requested attention gradient");
            };
            let words = raw_words(gradient);
            (0..tensor.shape().iter().product())
                .map(|mut index: usize| {
                    let mut offset = tensor.byte_offset() as isize;
                    for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev()
                    {
                        offset += (index % extent) as isize * stride;
                        index /= extent;
                    }
                    words[offset as usize / 2]
                })
                .collect()
        })
        .collect()
}

fn observe(
    workers: (&mut IsolatedWorker, &mut IsolatedWorker),
    scenario: &Scenario,
    case: (&str, &Fixture, &[u8]),
) -> String {
    let (label, fixture, attributes) = case;
    let operands = half_storage::logical_operands(fixture, scenario.brain);
    let mut shape = operands[0].shape.clone();
    *shape.last_mut().unwrap() = *operands[2].shape.last().unwrap();
    let seed: Vec<_> = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let evaluation = typed_attention::evaluate(&operands, (attributes, Some(&seed)), true)
        .unwrap()
        .stored_gradients(fixture, scenario.brain);
    let mut evidence = String::new();
    for order in [0, 1] {
        let mut request = CaseRequest::new(
            label,
            ("scaled_dot_product_attention", "1.0.0"),
            (attributes.to_vec(), fixture.encode().unwrap()),
        );
        if order == 1 {
            request = request
                .with_run_kind(RunKind::Vjp)
                .with_seed(EncodedTensor::new(
                    shape.iter().map(|&extent| extent as u64).collect(),
                    scenario
                        .seed
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                ));
        }

        let actual = split(workers.0.execute(&request).unwrap());
        let native = split(workers.1.execute(&request).unwrap());

        let mut independent = Vec::new();
        for (engine, (outputs, gradients)) in [("candidate", &actual), ("native", &native)] {
            let output = evaluation.accepts_half(outputs[0].bytes(), None, scenario.brain);
            let gradients: Vec<_> = gradients
                .iter()
                .enumerate()
                .map(|(slot, gradient)| {
                    let GradSlot::Defined(gradient) = gradient else {
                        return false;
                    };
                    evaluation.accepts_half(gradient.bytes(), Some(slot), scenario.brain)
                })
                .collect();
            independent.push((engine, output, gradients));
        }

        evidence.push_str(&format!("variant={label} order={order} shape={shape:?} attributes={attributes:?} seed={:?}\ncandidate_output={:?}\nnative_output={:?}\ncandidate_storage_gradients={:?}\nnative_storage_gradients={:?}\ncandidate_logical_gradients={:?}\nnative_logical_gradients={:?}\nindependent={independent:?}\n",
            scenario.seed, actual.0.iter().map(raw_words).collect::<Vec<_>>(), native.0.iter().map(raw_words).collect::<Vec<_>>(),
            actual.1.iter().map(|slot| match slot { GradSlot::Defined(value) => (value.shape().to_vec(), raw_words(value)), _ => (vec![], vec![]) }).collect::<Vec<_>>(),
            native.1.iter().map(|slot| match slot { GradSlot::Defined(value) => (value.shape().to_vec(), raw_words(value)), _ => (vec![], vec![]) }).collect::<Vec<_>>(),
            logical_gradients(fixture, &actual.1), logical_gradients(fixture, &native.1),
        ));

        assert!(
            independent[0].1 && independent[0].2.iter().all(|&passed| passed),
            "candidate oracle {label}"
        );
    }

    evidence
}

fn record(root: &Path, scenario: &Scenario, variant: (&str, &Fixture, &[u8]), evidence: &str) {
    let directory = root.join(format!("{}_{}", scenario.name, variant.0));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("fixture.bin");
    std::fs::write(&path, variant.1.encode().unwrap()).unwrap();
    std::fs::write(directory.join("attributes.bin"), variant.2).unwrap();
    std::fs::write(
        directory.join("seed.bin"),
        scenario
            .seed
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(directory.join("observations.txt"), evidence).unwrap();

    writeln!(
        std::io::stdout().lock(),
        "fixture_sha256={}\n{evidence}",
        file_sha256(&path).unwrap()
    )
    .unwrap();
}

#[test]
#[ignore = "requires assigned independent workers and raw-observation artifact directory"]
fn native_half_attention_equivalent_layout_rank_and_gqa_routes_publish_complete_words() {
    let root = PathBuf::from(
        std::env::var_os("TS_FINAL_PACKET_RUNTIME_DIR").expect("probe evidence directory"),
    );
    let mut observations = 0;
    for capability in ["default", "avx2"] {
        for threads in [1, 4] {
            let mut candidate = worker(WorkerRole::Candidate, capability, threads);
            let mut reference = worker(WorkerRole::Reference, capability, threads);
            let root = root.join(format!("{capability}_{threads}"));

            for brain in [false, true] {
                for scenario in super::super::scenarios(brain)
                    .into_iter()
                    .filter(|scenario| {
                        scenario.name.ends_with("_blhe_transposed")
                            || scenario.name.contains("_gqa_")
                    })
                {
                    for (label, fixture, attributes) in variants(&scenario) {
                        let variant = (label, &fixture, attributes.as_slice());
                        let evidence =
                            observe((&mut candidate, &mut reference), &scenario, variant);
                        record(&root, &scenario, variant, &evidence);
                        observations += 2;
                    }
                }
            }

            candidate.shutdown().unwrap();
            reference.shutdown().unwrap();
        }
    }

    assert_eq!(observations, 288);
}
