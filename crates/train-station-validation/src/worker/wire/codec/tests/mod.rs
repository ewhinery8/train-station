use crate::ValidationErrorKind;
use crate::worker::{
    CaseRequest, EncodedTensor, Handshake, ProtocolLimits, WorkerOutcome, WorkerRole, decode_frame,
};

#[test]
fn handshake_and_outcome_roundtrip() {
    let encoded = Handshake::new(WorkerRole::Candidate, ProtocolLimits::DEFAULT.max_frame())
        .encode()
        .unwrap();
    let (kind, payload) = decode_frame(&encoded).unwrap();
    assert_eq!(kind, crate::MessageKind::Handshake);
    let decoded = Handshake::decode(payload).unwrap();
    assert_eq!(decoded.role(), WorkerRole::Candidate);

    let request = CaseRequest::new("case-0", ("add", "1.0.0"), (Vec::new(), b"fx".to_vec()));
    let frame = request.encode(ProtocolLimits::DEFAULT).unwrap();
    let (kind, payload) = decode_frame(&frame).unwrap();
    assert_eq!(kind, crate::MessageKind::Request);
    let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    assert_eq!(decoded.case_id(), "case-0");

    let outcome = WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![2], vec![0, 1, 2, 3])]);
    let frame = outcome.encode("case-0", ProtocolLimits::DEFAULT).unwrap();
    let (kind, payload) = decode_frame(&frame).unwrap();
    assert_eq!(kind, crate::MessageKind::Reply);
    let (case_id, decoded) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    assert_eq!(case_id, "case-0");
    assert!(matches!(decoded, WorkerOutcome::Outputs(_)));

    let failure = WorkerOutcome::Failure {
        kind: ValidationErrorKind::Setup,
        message: "bad".to_string(),
        operation_kind: None,
        mutation_atomic: true,
    };

    let frame = failure.encode("case-1", ProtocolLimits::DEFAULT).unwrap();
    let (_, decoded) =
        WorkerOutcome::decode(decode_frame(&frame).unwrap().1, ProtocolLimits::DEFAULT).unwrap();
    assert!(matches!(decoded, WorkerOutcome::Failure { .. }));
}

#[test]
fn transfer_boundary_error_roundtrips_without_changing_existing_tags() {
    let failure = WorkerOutcome::Failure {
        kind: ValidationErrorKind::Operation,
        message: "incompatible transport".into(),
        operation_kind: Some(train_station::ErrorKind::Transfer),
        mutation_atomic: true,
    };
    let frame = failure.encode("transfer", ProtocolLimits::DEFAULT).unwrap();
    let (_, decoded) =
        WorkerOutcome::decode(decode_frame(&frame).unwrap().1, ProtocolLimits::DEFAULT).unwrap();

    assert!(matches!(
        decoded,
        WorkerOutcome::Failure {
            operation_kind: Some(train_station::ErrorKind::Transfer),
            mutation_atomic: true,
            ..
        }
    ));
}

#[test]
fn force_schedule_and_path_id_roundtrip() {
    let request = CaseRequest::new("case-1", ("add", "1.0.0"), (Vec::new(), b"fx".to_vec()))
        .with_force_schedule(("add_cpu_scalar", "1.0.0"), ("serial-scalar-cleanup", 1));

    let frame = request.encode(ProtocolLimits::DEFAULT).unwrap();
    let (_, payload) = decode_frame(&frame).unwrap();
    let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    let force = decoded.force_path().expect("force");
    assert_eq!(force.name(), "add_cpu_scalar");
    assert_eq!(force.configuration(), Some("serial-scalar-cleanup"));
    assert_eq!(force.workers(), Some(1));

    let outcome = WorkerOutcome::Checked {
        outputs: vec![],
        grads: vec![],
        paths: vec![crate::worker::PathId::with_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("serial-scalar-cleanup", 1),
        )],
    };

    let frame = outcome.encode("case-1", ProtocolLimits::DEFAULT).unwrap();
    let (_, payload) = decode_frame(&frame).unwrap();
    let (_, decoded) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
    let WorkerOutcome::Checked { paths, .. } = decoded else {
        panic!("checked");
    };

    assert_eq!(paths[0].configuration(), "serial-scalar-cleanup");
    assert_eq!(paths[0].workers(), 1);
    assert_eq!(
        paths[0].identifier(),
        "add_cpu_scalar@1.0.0+serial-scalar-cleanup@1"
    );
}

#[test]
fn timed_tracking_mask_roundtrip() {
    use crate::worker::{TimingScope, TimingTicket};

    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_shape((1, [2, 1, 1]), (1, [2, 1, 1]))
        .with_tracking(2);

    let request = CaseRequest::new("right-only", ("mul", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);
    let frame = request.encode(ProtocolLimits::DEFAULT).unwrap();
    let (_, payload) = decode_frame(&frame).unwrap();
    let decoded = CaseRequest::decode(payload, ProtocolLimits::DEFAULT).unwrap();

    let timed = decoded.timing().unwrap();
    assert!(!timed.tracks(0));
    assert!(timed.tracks(1));
}

#[test]
fn lifecycle_request_seed_presence_flag_rejects_nonboolean_bytes() {
    use crate::worker::{RunKind, TimingScope, TimingTicket};

    let limits = ProtocolLimits::DEFAULT;
    for run_kind in [RunKind::Forward, RunKind::DispatchProof] {
        let request = CaseRequest::new("seed-flag", ("mul", "1.0.0"), (vec![], vec![]))
            .with_run_kind(run_kind)
            .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1));

        let frame = request.encode(limits).unwrap();
        let (_, payload) = decode_frame(&frame).unwrap();
        assert_eq!(CaseRequest::decode(payload, limits).unwrap(), request);

        let ticket = payload
            .windows(4)
            .position(|bytes| bytes == b"TSTM")
            .unwrap();
        assert_eq!(payload[ticket - 1], 0);

        for value in [2, 255] {
            let mut fault = payload.to_vec();
            fault[ticket - 1] = value;
            let error = CaseRequest::decode(&fault, limits).unwrap_err();
            assert!(error.message().contains("seed flag"));
        }
    }
}
