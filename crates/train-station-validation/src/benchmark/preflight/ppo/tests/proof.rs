//! Authentic scalar W03 samples and the preserved B3a signed-zero vector VJP control.

use std::path::{Path, PathBuf};

use train_station::CpuThreading;

use crate::benchmark::preflight::execute::Execution;
use crate::benchmark::preflight::frozen::{LIMITS, seed_fixture, staged, values_fixture, words};
use crate::benchmark::preflight::ppo::{VALUE_DIVISOR, VALUE_SEED, fixture, specification};
use crate::benchmark::preflight::{PreflightRequest, replay};
use crate::ml_workload::{Scope, words_to_bytes};
use crate::worker::stages::Stage;
use crate::worker::{
    CaseRequest, PublicationRole, TimingScope, TimingTicket, WorkerOutcome, decode_frame_with,
};

#[test]
#[ignore = "requires independent candidate, source-matched native worker and pinned Python"]
fn ppo64_three_role_updates_strict_replay() {
    run(&[update_request(false), update_request(true)]);
}

#[test]
#[ignore = "requires independent candidate, source-matched native worker and pinned Python"]
fn ppo64_singleton_seeded_backward_matches_bits_and_strict_replays() {
    run(&[seeded_request()]);
}

fn run(requests: &[CaseRequest]) {
    let required =
        |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    let output = required("TMPDIR").join(format!("b3c-three-role-{}", std::process::id()));
    let options = PreflightRequest {
        execute: true,
        matrices: Vec::new(),
        scopes: vec![TimingScope::ForwardWarm, TimingScope::ForwardBackward],
        cases: vec!["workload-ppo64-step-".into()],
        output: output.clone(),
        candidate: required("FR_CANDIDATE"),
        reference: required("FR_NATIVE_WORKER"),
        python: required("FR_PYTHON"),
        wheel: PathBuf::new(),
        workload_fixtures: None,
    };
    let execution = Execution::new(&options);
    for request in requests {
        assert!(execution.selects(request));
        let identity = execution.run(request).unwrap();
        let directory = output.join("completed").join(identity);
        replay(
            &directory,
            (&options.candidate, &options.reference, &options.python),
        )
        .unwrap();
        if request.seed().is_some() || request.timing().unwrap().tracking() == 31 {
            let expected = publications(&directory.join("candidate.bin"));
            for role in ["libtorch", "pytorch-python-eager"] {
                assert_eq!(
                    publications(&directory.join(format!("{role}.bin"))),
                    expected
                );
            }
        }
    }
}

fn update_request(changing: bool) -> CaseRequest {
    let spec = specification(changing);
    let shapes: Vec<_> = spec
        .input_specs()
        .into_iter()
        .map(|input| input.shape)
        .collect();
    staged(
        (
            format!("workload-ppo64-step-changing{changing}-scalar-loss-Update-forward_warm-caller-only-w1"),
            "graph_probe",
        ),
        Stage::new(
            words_to_bytes(&spec.to_scoped_words(Scope::Update).unwrap()),
            fixture(&shapes, 0, (VALUE_SEED, VALUE_DIVISOR)),
            None,
        ),
        (
            CpuThreading::CallerOnly,
            TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0).with_warmup(1),
        ),
    )
    .unwrap()
}

fn seeded_request() -> CaseRequest {
    let shapes = [vec![64, 64], vec![64], vec![64, 64], vec![64], vec![1, 64]];
    staged(
        (
            "workload-ppo64-step-seeded-vector-batch1-forward_backward-caller-only-w1".into(),
            "graph_probe",
        ),
        Stage::new(
            words(&[28, 1]),
            values_fixture(&shapes, ("f32", 31), false),
            Some(seed_fixture(&[1, 64], "f32")),
        ),
        (
            CpuThreading::CallerOnly,
            TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(31),
        ),
    )
    .unwrap()
}

fn publications(
    path: &Path,
) -> (
    Vec<crate::worker::PublicationSlot>,
    Vec<crate::worker::EncodedTensor>,
) {
    let bytes = std::fs::read(path).unwrap();
    let (_, payload) = decode_frame_with(&bytes, LIMITS).unwrap();
    let (_, outcome) = WorkerOutcome::decode(payload, LIMITS).unwrap();
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = outcome
    else {
        panic!("W03 must complete its declared lifecycle")
    };
    let gradients: Vec<_> = facts
        .slots()
        .iter()
        .filter(|slot| slot.role() == PublicationRole::InputGradient)
        .cloned()
        .collect();
    assert_eq!(gradients.len(), 5);
    let values: Vec<_> = gradients
        .iter()
        .map(|slot| publications[slot.payload().expect("requested gradient") as usize].clone())
        .collect();
    assert_eq!(
        values
            .iter()
            .map(|value| value.bytes().len() / 4)
            .sum::<usize>(),
        8384
    );
    (gradients, values)
}
