//! Isolated candidate worker handshake and seed-case execution.

use train_station_validation::worker::{
    BackendKind, IsolatedWorker, MessageKind, ProtocolLimits, WorkerConfiguration, WorkerOutcome,
    WorkerRole, WorkerSettings, decode_frame, seed_add_fixture,
};
use train_station_validation::{CaseRequest, ValidationErrorKind};

mod common;

use common::candidate_bin;

#[test]
fn candidate_child_handshake_and_seed_add() {
    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&candidate_bin(), config).unwrap();
    let handshake = worker.handshake(WorkerRole::Candidate).unwrap();
    assert_eq!(handshake.role(), WorkerRole::Candidate);

    let request = CaseRequest::new(
        "seed-add",
        ("add", "1.0.0"),
        (Vec::new(), seed_add_fixture().encode().unwrap()),
    );

    match worker.execute(&request).unwrap() {
        WorkerOutcome::Checked { outputs, paths, .. } => {
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape(), &[2]);
            let bytes = outputs[0].bytes();
            let left = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let right = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
            assert_eq!([left, right], [4.0, 6.0]);
            assert!(!paths.is_empty(), "forward run recorded no selected path");
        }
        WorkerOutcome::Failure { kind, message, .. } => {
            panic!("seed add failed: {kind:?} {message}");
        }
        WorkerOutcome::Outputs(_) => panic!("seed add recorded no selected paths"),
        WorkerOutcome::Timed { .. } => panic!("seed add used timed outcome"),
        WorkerOutcome::Completed { .. } => panic!("seed add used lifecycle proof outcome"),
    }

    let receipt = worker.finish().unwrap();
    assert_eq!(receipt.code(), 0);
}

#[test]
fn completed_samples_roundtrip_before_natural_worker_exit() {
    completed_sample(&candidate_bin(), WorkerRole::Candidate);
    #[cfg(feature = "libtorch-reference")]
    completed_sample(&common::reference_bin(), WorkerRole::Reference);
}

fn completed_sample(path: &std::path::Path, role: WorkerRole) {
    let configuration =
        WorkerConfiguration::new(role, BackendKind::Cpu, WorkerSettings::DEFAULT).unwrap();
    let mut worker = IsolatedWorker::spawn(path, configuration).unwrap();
    worker.handshake(role).unwrap();

    let limits = ProtocolLimits::DEFAULT;
    let request = CaseRequest::new(
        "natural-exit-add",
        ("add", "1.0.0"),
        (Vec::new(), seed_add_fixture().encode().unwrap()),
    );

    let request_frame = request.encode(limits).unwrap();
    let (kind, payload) = decode_frame(&request_frame).unwrap();
    assert_eq!(kind, MessageKind::Request);
    let request = CaseRequest::decode(payload, limits).unwrap();

    let outcome = worker.execute(&request).unwrap();
    let frame = outcome.encode(request.case_id(), limits).unwrap();
    let (kind, payload) = decode_frame(&frame).unwrap();
    assert_eq!(kind, MessageKind::Reply);
    let (case_id, decoded) = WorkerOutcome::decode(payload, limits).unwrap();
    assert_eq!(case_id, request.case_id());
    assert_eq!(decoded, outcome);

    let outputs = match &decoded {
        WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. } => outputs,
        other => panic!("expected completed numerical output: {other:?}"),
    };
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[2]);
    assert_eq!(outputs[0].bytes(), common::f32_bytes(&[4.0, 6.0]));

    let pid = worker.id();
    let receipt = worker.finish().unwrap();
    assert_eq!(receipt.pid(), pid);
    assert_eq!(receipt.code(), 0);
}

#[test]
fn candidate_handshake_rejects_a_substituted_reference_role() {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Reference,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&candidate_bin(), configuration).unwrap();
    let error = worker.handshake(WorkerRole::Reference).unwrap_err();
    assert_eq!(error.kind(), ValidationErrorKind::Process);
    assert!(error.message().contains("handshake role"));
    worker.shutdown().unwrap();
}

#[test]
fn truncated_worker_is_process_error() {
    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT.with_timeout_milliseconds(300),
    )
    .unwrap();

    let mut worker = IsolatedWorker::spawn(&candidate_bin(), config).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    let error = worker
        .execute(&CaseRequest::new(
            "bad",
            ("missing", "9.9.9"),
            (Vec::new(), seed_add_fixture().encode().unwrap()),
        ))
        .unwrap();

    match error {
        WorkerOutcome::Failure { kind, .. } => assert_eq!(kind, ValidationErrorKind::Setup),
        WorkerOutcome::Outputs(_)
        | WorkerOutcome::Checked { .. }
        | WorkerOutcome::Timed { .. }
        | WorkerOutcome::Completed { .. } => {
            panic!("missing adapter must be a failure")
        }
    }

    let _ = worker.shutdown();
}
