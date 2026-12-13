//! Exact work and dispatch survive scheduling and the request wire independently.

use crate::benchmark::scopes::WorkItem;
use crate::worker::{
    CaseRequest, EncodedTensor, MessageKind, ProtocolLimits, RunKind, TimingScope,
};

fn round_trip(request: &CaseRequest) -> CaseRequest {
    let bytes = request.encode(ProtocolLimits::DEFAULT).unwrap();
    let (kind, payload) = crate::worker::read_frame(&mut std::io::Cursor::new(bytes)).unwrap();
    assert_eq!(kind, MessageKind::Request);
    CaseRequest::decode(&payload, ProtocolLimits::DEFAULT).unwrap()
}

#[test]
fn exact_timing_request_preserves_run_seed_and_complete_force_identity() {
    let exact = CaseRequest::new(
        "fixture-identity",
        ("matmul", "1.0.0"),
        (vec![7, 8], vec![9, 10, 11]),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(vec![2, 3], vec![12; 24]));

    for exact in [
        exact.clone(),
        exact
            .clone()
            .with_force_path("matmul_complex_packed_cpu", "1.0.0"),
        exact.with_force_schedule(
            ("matmul_complex_packed_cpu", "1.0.0"),
            ("team2-complex-packed-scalar", 2),
        ),
    ] {
        let mut item = WorkItem::base("timing-identity".to_string(), "matmul", "literal");
        item.exact = Some(exact.clone());
        item.scope = TimingScope::ForwardBackward;
        item.workers = 4;
        item.tracking = 1;

        let request = super::super::request(&item, (3, 2, 0));

        assert_eq!(request.case_id(), item.case_id);
        assert_eq!(request.operation_name(), exact.operation_name());
        assert_eq!(request.semantic_version(), exact.semantic_version());
        assert_eq!(request.attributes(), exact.attributes());
        assert_eq!(request.fixture(), exact.fixture());
        assert_eq!(request.run_kind(), exact.run_kind());
        assert_eq!(request.seed(), exact.seed());
        assert_eq!(request.force_path(), exact.force_path());
        assert_eq!(request.timing().unwrap().iterations(), 3);
        assert_eq!(request.timing().unwrap().warmup(), 2);
        assert_eq!(request.timing().unwrap().workers(), 4);
        assert_eq!(request.timing().unwrap().tracking(), 1);
        assert_eq!(round_trip(&request), request);

        let reference = super::super::reference_request(&request);
        assert!(reference.force_path().is_none());
        assert_eq!(reference.case_id(), request.case_id());
        assert_eq!(reference.operation_name(), request.operation_name());
        assert_eq!(reference.semantic_version(), request.semantic_version());
        assert_eq!(reference.attributes(), request.attributes());
        assert_eq!(reference.fixture(), request.fixture());
        assert_eq!(reference.run_kind(), request.run_kind());
        assert_eq!(reference.seed(), request.seed());
        assert_eq!(reference.timing(), request.timing());
        assert_eq!(round_trip(&reference), reference);
    }
}
