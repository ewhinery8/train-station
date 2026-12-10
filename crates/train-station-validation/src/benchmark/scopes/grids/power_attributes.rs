//! Frozen general scalar attributes, without a Cartesian shape/domain grid.

use super::super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

const FOUR: [u8; 4] = 4.0f32.to_le_bytes();

const GENERAL: [(&str, &[u8; 4]); 3] = [
    ("one-and-quarter", &1.25f32.to_le_bytes()),
    ("negative-two-and-quarter", &(-2.25f32).to_le_bytes()),
    ("four", &4.0f32.to_le_bytes()),
];

const EDGES: [(&str, &[u8; 4], TimingPattern); 6] = [
    (
        "high",
        &16_777_216.0f32.to_le_bytes(),
        TimingPattern::PowRange,
    ),
    (
        "positive-infinity",
        &f32::INFINITY.to_le_bytes(),
        TimingPattern::PowSpecial,
    ),
    (
        "negative-infinity",
        &f32::NEG_INFINITY.to_le_bytes(),
        TimingPattern::PowSpecial,
    ),
    (
        "nan",
        &f32::from_bits(0x7fc0_0123).to_le_bytes(),
        TimingPattern::PowSpecial,
    ),
    (
        "below-three-halves",
        &f32::from_bits(0x3fbf_ffff).to_le_bytes(),
        TimingPattern::PowVaried,
    ),
    (
        "above-three-halves",
        &f32::from_bits(0x3fc0_0001).to_le_bytes(),
        TimingPattern::PowVaried,
    ),
];

pub(super) fn rows(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = general_attribute_rows(scopes);
    items.extend(unit_four_rows(scopes));
    if scopes.contains(&TimingScope::ForwardWarm) {
        items.extend(edge_attribute_rows());
    }
    items
}

fn general_attribute_rows(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for (name, attributes) in GENERAL {
        for (numel, workers) in [(9u32, 1u32), (65537, 1), (3_211_264, 1), (3_211_264, 0)] {
            for scope in scopes {
                if *scope != TimingScope::ForwardWarm
                    && !(*scope == TimingScope::ForwardBackward && numel == 65537)
                {
                    continue;
                }
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    scope: *scope,
                    workers,
                    dims_a: [numel, 1, 1],
                    attributes,
                    pattern: TimingPattern::PowVaried,
                    ..WorkItem::base(
                        format!("pow_scalar-attribute-{name}-varied-n{numel}-{grant}"),
                        "pow_scalar",
                        "power-attribute",
                    )
                });
            }
        }
    }
    items
}

fn unit_four_rows(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for (numel, workers, scope) in [
        (3_211_264u32, 1u32, TimingScope::ForwardWarm),
        (3_211_264, 0, TimingScope::ForwardWarm),
        (65537, 1, TimingScope::ForwardBackward),
    ] {
        if !scopes.contains(&scope) {
            continue;
        }
        let grant = if workers == 1 { "serial" } else { "pooled" };
        items.push(WorkItem {
            scope,
            workers,
            dims_a: [numel, 1, 1],
            attributes: &FOUR,
            pattern: TimingPattern::Repeated,
            ..WorkItem::base(
                format!("pow_scalar-attribute-four-unit-n{numel}-{grant}"),
                "pow_scalar",
                "power-attribute",
            )
        });
    }
    items
}

fn edge_attribute_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for (name, attributes, pattern) in EDGES {
        for numel in [9u32, 65537] {
            if numel == 9 && pattern == TimingPattern::PowVaried {
                continue;
            }
            let pattern = if numel == 9 {
                TimingPattern::Repeated
            } else {
                pattern
            };
            items.push(WorkItem {
                workers: 1,
                dims_a: [numel, 1, 1],
                attributes,
                pattern,
                ..WorkItem::base(
                    format!("pow_scalar-attribute-{name}-{pattern:?}-n{numel}-serial"),
                    "pow_scalar",
                    "power-attribute",
                )
            });
        }
    }
    items
}

#[cfg(test)]
mod tests;
