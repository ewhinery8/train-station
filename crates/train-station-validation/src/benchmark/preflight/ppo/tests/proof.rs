//! Authentic scalar W03 samples, the preserved B3a signed-zero vector VJP control and the
//! frozen recipe's native-only conditioning, through the role workers.

use std::path::{Path, PathBuf};

use train_station::CpuThreading;

use super::step_conditioning;
use crate::benchmark::preflight::census::digest;
use crate::benchmark::preflight::execute::Execution;
use crate::benchmark::preflight::frozen::{LIMITS, seed_fixture, staged, values_fixture, words};
use crate::benchmark::preflight::launch::Launcher;
use crate::benchmark::preflight::ppo::{VALUE_DIVISOR, VALUE_SEED, fixture, specification};
use crate::benchmark::preflight::{PreflightRequest, replay};
use crate::ml_workload::{Precision, Scope, WorkloadSpec, words_to_bytes};
use crate::worker::stages::Stage;
use crate::worker::{
    CaseRequest, GradSlot, IsolatedWorker, PublicationRole, TimingScope, TimingTicket,
    WorkerOutcome, decode_frame_with, file_sha256,
};

#[test]
fn ppo64_three_role_updates_strict_replay() {
    run(&[update_request(false), update_request(true)]);
}

#[test]
fn ppo64_singleton_seeded_backward_matches_bits_and_strict_replays() {
    run(&[seeded_request()]);
}

fn run(requests: &[CaseRequest]) {
    let output = std::env::temp_dir().join(format!("b3c-three-role-{}", std::process::id()));
    let (candidate, reference, python) =
        crate::benchmark::preflight::tests::lifecycle_tests::roles();
    let options = PreflightRequest {
        execute: true,
        matrices: Vec::new(),
        scopes: vec![TimingScope::ForwardWarm, TimingScope::ForwardBackward],
        cases: vec!["workload-ppo64-step-".into()],
        output: output.clone(),
        candidate,
        reference,
        python,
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

#[test]
fn ppo64_frozen_recipe_clears_native_conditioning_for_every_scalar_case() {
    let native = crate::worker::test_worker("FR_NATIVE_WORKER", "train-station-reference");
    let directory = std::env::temp_dir().join(format!("b3c-native-frozen-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    freeze_sources(&directory);
    let launcher = Launcher::Native(&native);
    let mut worker = launcher.spawn().unwrap();
    worker.handshake(launcher.role()).unwrap();
    let mut admissible = true;
    let mut record = String::from("changing\tscope\tupdate\tratio\n");
    for changing in [false, true] {
        for scope in [Scope::Update, Scope::ForwardBackward] {
            let spec = specification(changing);
            let label = format!("frozen-changing{changing}-{scope:?}");
            let shadow = native_shadow(
                &mut worker,
                (&spec, scope),
                (&directory, &label, VALUE_DIVISOR),
            );
            let layout: Vec<_> = spec
                .layout()
                .into_iter()
                .filter(|segment| scope.includes(segment.group))
                .collect();
            let (ratios, passes) = step_conditioning(&layout, &shadow);
            admissible &= passes;
            for (step, ratio) in ratios.into_iter().enumerate() {
                record.push_str(&format!("{changing}\t{scope:?}\t{step}\t{ratio:.17}\n"));
            }
        }
    }
    std::fs::write(directory.join("conditioning.tsv"), record).unwrap();
    finish_native(worker, &native, &directory);
    assert!(
        admissible,
        "frozen W03 recipe fails native-only conditioning; see {}",
        directory.display()
    );
}

fn finish_native(worker: IsolatedWorker, native: &Path, directory: &Path) {
    if cfg!(target_os = "linux") {
        let maps = worker.loader_maps().unwrap();
        assert!(maps.contains("libtorch_cpu"));
        std::fs::write(directory.join("native-maps.txt"), maps).unwrap();
    }
    let exit = worker.finish().unwrap();
    assert_eq!(exit.code(), 0);
    assert!(!exit.stderr_truncated());
    std::fs::write(directory.join("native-stderr.txt"), exit.stderr()).unwrap();
    std::fs::write(
        directory.join("native-exit.tsv"),
        format!(
            "pid\tcode\tworker_sha256\n{}\t{}\t{}\n",
            exit.pid(),
            exit.code(),
            file_sha256(native).unwrap()
        ),
    )
    .unwrap();
}

fn freeze_sources(directory: &Path) {
    let root = crate::support_ledger::workspace_root();
    let mut paths = Vec::new();
    for source in [
        "ppo.rs",
        "ppo/tests/mod.rs",
        "ppo/tests/proof.rs",
        "frozen.rs",
        "launch.rs",
    ] {
        paths.push(
            root.join("crates/train-station-validation/src/benchmark/preflight")
                .join(source),
        );
    }
    let mut pending = vec![
        root.join("crates/train-station-validation/src/ml_workload"),
        root.join("crates/train-station-validation/native"),
    ];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let mut manifest = String::from("source\tsha256\n");
    for path in paths {
        manifest.push_str(&format!(
            "{}\t{}\n",
            path.strip_prefix(&root).unwrap().display(),
            file_sha256(&path).unwrap()
        ));
    }
    std::fs::write(directory.join("sources.tsv"), manifest).unwrap();
}

fn native_shadow(
    worker: &mut IsolatedWorker,
    (spec, scope): (&WorkloadSpec, Scope),
    (directory, label, divisor): (&Path, &str, usize),
) -> Vec<f64> {
    let shapes: Vec<_> = spec
        .input_specs()
        .into_iter()
        .map(|input| input.shape)
        .collect();
    let mut shadow_spec = spec.clone();
    shadow_spec.precision = Precision::F64Shadow;
    let request = CaseRequest::new(
        label,
        ("graph_probe", "1.0.0"),
        (
            words_to_bytes(&shadow_spec.to_scoped_words(scope).unwrap()),
            fixture(&shapes, 0, (101, divisor))
                .encode_with(LIMITS)
                .unwrap(),
        ),
    );
    let frame = request.encode(LIMITS).unwrap();
    std::fs::write(directory.join(format!("{label}.request.bin")), &frame).unwrap();
    let outcome = worker.execute(&request).unwrap();
    let raw = outcome.encode(request.case_id(), LIMITS).unwrap();
    std::fs::write(directory.join(format!("{label}.outcome.bin")), &raw).unwrap();
    std::fs::write(
        directory.join(format!("{label}.sha256")),
        format!("{}  request\n{}  outcome\n", digest(&frame), digest(&raw)),
    )
    .unwrap();
    let outputs = match outcome {
        WorkerOutcome::Outputs(outputs) => outputs,
        WorkerOutcome::Checked { outputs, grads, .. }
            if grads
                .iter()
                .all(|gradient| matches!(gradient, GradSlot::Unused)) =>
        {
            outputs
        }
        other => panic!("native-only shadow did not complete: {other:?}"),
    };
    let [output] = outputs.as_slice() else {
        panic!("native-only shadow requires one packed output")
    };
    let count: usize = spec
        .layout()
        .iter()
        .filter(|segment| scope.includes(segment.group))
        .map(|segment| segment.len)
        .sum();
    assert_eq!(output.shape(), [count as u64]);
    assert_eq!(output.bytes().len(), count * 8);
    output
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}
