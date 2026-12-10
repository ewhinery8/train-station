//! Frozen step90 populations; every scope/shape is selected before timing.
use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};
const fn attributes(words: [u64; 3]) -> [u8; 24] {
    let mut bytes = [0; 24];
    let mut word = 0;
    while word < 3 {
        let encoded = words[word].to_le_bytes();
        let mut byte = 0;
        while byte < 8 {
            bytes[word * 8 + byte] = encoded[byte];
            byte += 1;
        }
        word += 1;
    }
    bytes
}

const NORM: [u8; 24] = attributes([1, 1, 1e-5f64.to_bits()]);
const ENTROPY: [u8; 24] = attributes([1, (-100i64) as u64, 0.2f64.to_bits()]);
const ATTENTION: [u8; 24] = attributes([0, 0, 0]);
const ATTENTION_MASK: [u8; 24] = attributes([0, 2, 0]);

pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for &scope in scopes {
        if !matches!(
            scope,
            TimingScope::ForwardWarm
                | TimingScope::ForwardBackward
                | TimingScope::BackwardOnly
                | TimingScope::RetainedBackward
        ) {
            continue;
        }
        for (operation, attrs, dimensions, label) in [
            ("layer_norm", &NORM, [4, 7, 1], "tiny"),
            ("layer_norm", &NORM, [32, 1025, 1], "boundary"),
            ("layer_norm", &NORM, [256, 4096, 1], "large"),
            ("rms_norm", &NORM, [4, 7, 1], "tiny"),
            ("rms_norm", &NORM, [32, 1025, 1], "boundary"),
            ("rms_norm", &NORM, [256, 4096, 1], "large"),
            ("cross_entropy", &ENTROPY, [4, 7, 1], "tiny"),
            ("cross_entropy", &ENTROPY, [32, 1025, 1], "boundary"),
            ("cross_entropy", &ENTROPY, [256, 4096, 1], "large"),
        ] {
            for workers in [1, 4] {
                items.push(WorkItem {
                    scope,
                    workers,
                    rank_a: 2,
                    dims_a: dimensions,
                    attributes: attrs,
                    tracking: if operation == "cross_entropy" { 1 } else { 3 },
                    ..WorkItem::base(
                        format!("training-{operation}-{label}-w{workers}-{scope:?}"),
                        operation,
                        label,
                    )
                });
            }
        }
        for (label, query, keys, attrs) in [
            ("tiny", [3, 5, 1], [7, 4, 1], &ATTENTION),
            ("boundary", [17, 33, 1], [1025, 17, 1], &ATTENTION),
            ("large", [128, 64, 1], [1024, 64, 1], &ATTENTION),
            ("floatmask", [17, 33, 1], [65, 17, 1], &ATTENTION_MASK),
        ] {
            for workers in [1, 4] {
                items.push(WorkItem {
                    scope,
                    workers,
                    rank_a: 2,
                    dims_a: query,
                    rank_b: 2,
                    dims_b: keys,
                    attributes: attrs,
                    tracking: if label == "floatmask" { 15 } else { 7 },
                    ..WorkItem::base(
                        format!("training-attention-{label}-w{workers}-{scope:?}"),
                        "scaled_dot_product_attention",
                        label,
                    )
                });
            }
        }
        for operation in ["layer_norm", "rms_norm"] {
            items.push(WorkItem {
                scope,
                workers: 1,
                rank_a: 2,
                dims_a: [32, 33, 1],
                attributes: &NORM,
                tracking: 3,
                pattern: TimingPattern::Transposed,
                ..WorkItem::base(
                    format!("training-{operation}-strided-{scope:?}"),
                    operation,
                    "strided",
                )
            });
        }
    }
    let controls: Vec<_> = items
        .iter()
        .map(|item| {
            let operation = match item.operation {
                "layer_norm" => "layer_norm_primitives",
                "rms_norm" => "rms_norm_primitives",
                "cross_entropy" => "cross_entropy_primitives",
                _ => "scaled_dot_product_attention_primitives",
            };
            WorkItem {
                case_id: item.case_id.replace("training-", "training-primitive-"),
                operation,
                ..item.clone()
            }
        })
        .collect();
    items.extend(controls);
    items
}
