//! Bounded convolution timing cases, with matched native calls and live output lifetimes.
use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};
const fn attributes(padding: u64) -> [u8; 64] {
    let values = [1u64, 1, padding, padding, 1, 1, 1, 0];
    let mut bytes = [0; 64];
    let mut word = 0;
    while word < 8 {
        let encoded = values[word].to_le_bytes();
        let mut lane = 0;
        while lane < 8 {
            bytes[word * 8 + lane] = encoded[lane];
            lane += 1;
        }
        word += 1;
    }
    bytes
}

const VALID: [u8; 64] = attributes(0);
const PADDED: [u8; 64] = attributes(1);
pub(super) fn convolution_bench(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut cases = Vec::new();

    for scope in scopes {
        for workers in [1, 0] {
            for (name, operation, left, right, attributes) in [
                ("conv1d-tiny", "conv1d", [1, 2, 7], [3, 2, 3], &VALID),
                (
                    "conv1d-boundary",
                    "conv1d",
                    [1, 8, 131],
                    [17, 8, 3],
                    &PADDED,
                ),
                ("conv2d-tiny", "conv2d", [1, 3, 3], [1, 1, 1], &VALID),
                (
                    "conv2d-resnet-1x1",
                    "conv2d",
                    [64, 56, 56],
                    [64, 64, 1],
                    &VALID,
                ),
                (
                    "conv2d-resnet-3x3",
                    "conv2d",
                    [64, 56, 56],
                    [64, 64, 3],
                    &PADDED,
                ),
                (
                    "conv2d-resnet-3x3-512out",
                    "conv2d",
                    [64, 56, 56],
                    [512, 64, 3],
                    &PADDED,
                ),
            ] {
                let item = WorkItem {
                    scope: *scope,
                    workers,
                    rank_a: 3,
                    dims_a: left,
                    rank_b: 3,
                    dims_b: right,
                    attributes,
                    tracking: 3,
                    ..WorkItem::base(
                        format!(
                            "{name}-{}-{}",
                            if workers == 1 { "serial" } else { "pooled" },
                            scope.as_str()
                        ),
                        operation,
                        "convolution",
                    )
                };

                if operation == "conv2d" && name.starts_with("conv2d-resnet-3x3") {
                    cases.push(WorkItem {
                        case_id: format!("{}-channels-last", item.case_id),
                        pattern: TimingPattern::ConvChannelsLast,
                        ..item.clone()
                    });
                }

                cases.push(item);
            }
        }
    }

    cases
}
