//! Exact Eq timing requests remain representable through publication and wire limits.

#[test]
fn half_equality_benchmark_request_and_publication_share_exact_inputs() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items =
        crate::benchmark::scopes::schedule(&hardware, &[crate::worker::TimingScope::ForwardWarm]);
    let item = items
        .iter()
        .find(|item| item.operation == "eq" && item.rank_a == 1)
        .unwrap();
    let request = super::super::request(item, (1, 0, 0));
    assert_eq!(request.timing().unwrap().tracking(), 0);
    let (fixture, seed) = crate::worker::fixture_snapshot(&request, false).unwrap();
    assert!(seed.is_none());
    assert_eq!(fixture.encode().unwrap(), request.fixture());
    assert_eq!(fixture.tensors().len(), 2);
}

#[test]
fn half_equality_largest_schedule_fits_negotiated_wire_and_snapshot() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items =
        crate::benchmark::scopes::schedule(&hardware, &[crate::worker::TimingScope::ForwardWarm]);
    let mut item = items
        .into_iter()
        .find(|item| item.operation == "eq" && item.rank_a == 1)
        .unwrap();
    item.dims_a = [4_000_000, 1, 1];
    item.dims_b = item.dims_a;
    item.rank_b = 1;
    let request = super::super::request(&item, (1, 0, 0));
    assert!(request.fixture().len() > crate::worker::ProtocolLimits::DEFAULT.max_frame());
    assert!(
        request
            .encode(crate::worker::ProtocolLimits::DEFAULT)
            .is_err()
    );
    assert!(
        request
            .encode(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap()
            .len()
            < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame()
    );
    let (fixture, seed) = crate::worker::fixture_snapshot(&request, false).unwrap();
    assert!(seed.is_none());
    assert_eq!(fixture.bases()[0].bytes().len(), 16_000_000);
    assert_eq!(fixture.bases()[1].bytes().len(), 16_000_000);
    assert_eq!(
        fixture
            .encode_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap(),
        request.fixture()
    );
}

#[test]
fn half_inequality_benchmark_request_publication_and_limits_match_equality() {
    let hardware = train_station::runtime::HardwareProfile::detect();
    let items =
        crate::benchmark::scopes::schedule(&hardware, &[crate::worker::TimingScope::ForwardWarm]);
    for operation in ["eq", "ne", "lt", "le", "gt", "ge"] {
        let mut item = items
            .iter()
            .find(|item| item.operation == operation && item.rank_a == 1)
            .unwrap()
            .clone();
        let request = super::super::request(&item, (1, 0, 0));
        assert_eq!(request.timing().unwrap().tracking(), 0);
        let (fixture, seed) = crate::worker::fixture_snapshot(&request, false).unwrap();
        assert!(seed.is_none());
        assert_eq!(fixture.encode().unwrap(), request.fixture());
        assert_eq!(fixture.tensors().len(), 2);
        item.dims_a = [4_000_000, 1, 1];
        item.dims_b = item.dims_a;
        let request = super::super::request(&item, (1, 0, 0));
        assert!(request.fixture().len() > crate::worker::ProtocolLimits::DEFAULT.max_frame());
        assert!(
            request
                .encode(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap()
                .len()
                < crate::worker::LITERAL_BINARY_TIMING_LIMITS.max_frame()
        );
    }
    // Unchanged controls keep generated fixtures, the default wire and tracked requests.
    for operation in ["add", "logical_and"] {
        let item = items
            .iter()
            .find(|item| item.operation == operation && item.rank_a == 1)
            .unwrap();
        assert_eq!(item.tracking, 3, "{operation}");
        assert!(super::super::request(item, (1, 0, 0)).fixture().is_empty());
    }
}
