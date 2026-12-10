//! Exact native vector and singleton-matrix observations for the same stored operands.

use std::io::Write;
use std::path::PathBuf;

use crate::Fixture;
use crate::correctness::dtype_half::{encode, operand, packed};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits,
    RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};

fn worker(role: WorkerRole, threads: u32) -> IsolatedWorker {
    let (variable, binary) = if role == WorkerRole::Candidate {
        ("TRAIN_STATION_CANDIDATE", "train-station-candidate")
    } else {
        ("TRAIN_STATION_REFERENCE", "train-station-reference")
    };

    let path = std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let mut path = std::env::current_exe().unwrap();
            path.pop();
            path.pop();
            path.join(binary)
        });

    let configuration = WorkerConfiguration::new(
        role,
        BackendKind::Cpu,
        WorkerSettings::new(threads, MathMode::Strict, ProtocolLimits::DEFAULT),
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&path, configuration).unwrap();
    worker.handshake(role).unwrap();
    worker
}

fn words(tensor: &EncodedTensor) -> Vec<u16> {
    let (words, remainder) = tensor.bytes().as_chunks::<2>();
    assert!(remainder.is_empty());
    words.iter().map(|word| u16::from_le_bytes(*word)).collect()
}

fn observe(worker: &mut IsolatedWorker, request: &CaseRequest) -> (Vec<u16>, Vec<Vec<u16>>) {
    let WorkerOutcome::Checked { outputs, grads, .. } = worker.execute(request).unwrap() else {
        panic!("checked matmul VJP required");
    };

    assert_eq!(outputs.len(), 1);
    assert_eq!(grads.len(), 2);

    (
        words(&outputs[0]),
        grads
            .iter()
            .map(|slot| {
                let GradSlot::Defined(tensor) = slot else {
                    panic!("both gradients requested")
                };
                words(tensor)
            })
            .collect(),
    )
}

#[test]
fn half_matrix_vector_and_singleton_matrix_pin_native_and_canonical_gradient_words() {
    let left = [-0.375f32, -0.25, -0.125, 0.0, 0.125, 0.25];
    let right = [-0.5f32, -0.25, 0.0];
    let seed = [0.5f32, -0.75];

    let canonical_left: Vec<_> = seed
        .iter()
        .flat_map(|&cotangent| {
            right
                .iter()
                .map(move |&factor| cotangent.mul_add(factor, 0.0))
        })
        .collect();
    let outer_left: Vec<_> = seed
        .iter()
        .flat_map(|&cotangent| right.iter().map(move |&factor| cotangent * factor))
        .collect();
    let right_gradient: Vec<_> = (0..3)
        .map(|column| left[3 + column].mul_add(seed[1], left[column].mul_add(seed[0], 0.0)))
        .collect();
    let expected_output: Vec<_> = left
        .as_chunks::<3>()
        .0
        .iter()
        .map(|row| {
            row.iter()
                .zip(right)
                .fold(0.0, |total, (&value, factor)| value.mul_add(factor, total))
        })
        .collect();

    let mut mismatches = Vec::new();
    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for brain in [false, true] {
            let encoded = |values: &[f32]| {
                values
                    .iter()
                    .map(|&value| encode(f64::from(value), brain))
                    .collect::<Vec<_>>()
            };

            for singleton in [false, true] {
                let (left_base, left_tensor) = operand("left", &left, &[2, 3], (brain, false));
                let (right_base, right_tensor) = operand(
                    "right",
                    &right,
                    if singleton { &[3, 1] } else { &[3] },
                    (brain, false),
                );
                let fixture =
                    Fixture::new(vec![left_base, right_base], vec![left_tensor, right_tensor]);
                let request = CaseRequest::new(
                    "N10-half-matrix-vector-zero-sign",
                    ("matmul", "1.0.0"),
                    (vec![], fixture.encode().unwrap()),
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(packed(
                    &seed,
                    if singleton { &[2, 1] } else { &[2] },
                    brain,
                    true,
                ));

                let actual = observe(&mut candidate, &request);
                let native = observe(&mut reference, &request);
                let canonical = vec![encoded(&canonical_left), encoded(&right_gradient)];
                let native_expected = vec![
                    encoded(if singleton {
                        &canonical_left
                    } else {
                        &outer_left
                    }),
                    encoded(&right_gradient),
                ];

                writeln!(std::io::stderr().lock(), "N10 matmul dtype={} threads={threads} singleton={singleton} candidate={actual:04x?} native={native:04x?} canonical={canonical:04x?} native_expected={native_expected:04x?}", if brain { "bf16" } else { "f16" }).unwrap();

                for (label, actual, expected) in [
                    (
                        "candidate forward",
                        vec![actual.0],
                        vec![encoded(&expected_output)],
                    ),
                    (
                        "native forward",
                        vec![native.0],
                        vec![encoded(&expected_output)],
                    ),
                    ("candidate gradient", actual.1, canonical),
                    ("native gradient", native.1, native_expected),
                ] {
                    if actual != expected {
                        mismatches.push(format!(
                            "brain={brain} threads={threads} singleton={singleton} {label}: actual={actual:04x?} expected={expected:04x?}"
                        ));
                    }
                }
            }
        }

        candidate.shutdown().unwrap();
        reference.shutdown().unwrap();
    }

    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
