pub(super) mod leaf_lifecycle;
pub(super) mod literal;
pub(super) mod scope;
pub(super) mod typed_arange;
pub(super) mod typed_tests;

use super::{materialize, operands_from};
use crate::worker::{CandidateRegistry, CaseRequest, TimingPattern, TimingScope, TimingTicket};

#[test]
fn convolution_channels_last_materialization_has_chw_axes_and_hwc_storage() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_shape((3, [2, 5, 7]), (3, [3, 2, 3]))
        .with_pattern(TimingPattern::ConvChannelsLast);
    let request = CaseRequest::new(
        "conv-live",
        ("conv2d", "1.0.0"),
        (crate::contract::ConvWords::default().encode(), Vec::new()),
    )
    .with_timing(ticket);

    let operands = operands_from(&CandidateRegistry::seed().unwrap(), &request, ticket).unwrap();
    let tensors = materialize(&operands).unwrap();
    assert_eq!(tensors[0].shape(), [2, 5, 7]);
    assert_eq!(tensors[0].layout().byte_strides(), [4, 56, 8]);
    assert_eq!(tensors[1].shape(), [3, 2, 3, 3]);

    assert!(TimingPattern::ConvChannelsLast.supports_operation("conv2d"));
    assert!(!TimingPattern::ConvChannelsLast.supports_operation("add"));
}
