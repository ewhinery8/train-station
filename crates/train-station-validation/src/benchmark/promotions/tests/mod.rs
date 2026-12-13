use std::collections::BTreeSet;

use crate::worker::{CaseRequest, ProtocolLimits, RunKind, TimingScope};

use super::{definitions, tensor_items};

#[test]
fn frozen_promotions_have_unique_typed_executable_requests_and_explicit_gaps() {
    let definitions = definitions().expect("frozen definitions");
    let items = tensor_items(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
        .expect("concrete requests");
    let owners: BTreeSet<_> = items.iter().map(|entry| entry.definition).collect();

    assert_eq!(definitions.len(), 54);
    assert_eq!(owners.len(), 53);
    assert!(items.iter().any(|entry| entry.reference_gap));

    let mut identifiers = BTreeSet::new();
    for entry in &items {
        assert!(identifiers.insert(&entry.item.case_id));
        let request = crate::benchmark::timing::request(&entry.item, (1, 0, 0));
        let encoded = request.encode(ProtocolLimits::DEFAULT).expect("encode");
        let (_, payload) =
            crate::worker::read_frame_with(&mut encoded.as_slice(), ProtocolLimits::DEFAULT)
                .expect("frame");
        let decoded =
            CaseRequest::decode(&payload, ProtocolLimits::DEFAULT).expect("strict request");

        assert_eq!(decoded, request);

        let (fixture, seed) = crate::worker::fixture_snapshot(
            &request,
            entry.item.scope == TimingScope::ForwardBackward,
        )
        .expect("every promotion timing selector imports its exact fixture");
        assert_eq!(fixture.encode().expect("exact fixture"), request.fixture());
        assert_eq!(seed.as_deref(), request.seed().map(|seed| seed.bytes()));

        let reference = crate::benchmark::timing::reference_request(&request);
        assert_eq!(
            crate::benchmark::timing::reference_admitted(&entry.item),
            !entry.reference_gap
        );
        assert_eq!(reference.fixture(), request.fixture());
        assert_eq!(reference.seed(), request.seed());
        assert!(reference.force_path().is_none());

        if entry.item.scope == TimingScope::ForwardBackward {
            assert_eq!(request.run_kind(), RunKind::Vjp);
            assert!(request.seed().is_some());
        }
    }
}
