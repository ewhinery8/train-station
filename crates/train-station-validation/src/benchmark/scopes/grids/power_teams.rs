//! Frozen neighbors of the scalar Pow compute-team cutoff.

use super::super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

pub(super) fn rows(scopes: &[TimingScope]) -> Vec<WorkItem> {
    const EXPONENT: [u8; 4] = 2.5f32.to_le_bytes();
    let mut items = Vec::new();
    for numel in [1_048_575u32, 1_048_576, 1_048_577] {
        for (domain, pattern) in [
            ("unit", TimingPattern::Repeated),
            ("varied", TimingPattern::PowVaried),
        ] {
            for workers in [1u32, 0] {
                let grant = if workers == 1 { "serial" } else { "pooled" };
                for scope in scopes {
                    if !matches!(
                        scope,
                        TimingScope::ForwardWarm | TimingScope::ForwardBackward
                    ) {
                        continue;
                    }
                    items.push(WorkItem {
                        scope: *scope,
                        workers,
                        dims_a: [numel, 1, 1],
                        attributes: &EXPONENT,
                        pattern,
                        ..WorkItem::base(
                            format!("pow_scalar-team-{domain}-n{numel}-{grant}"),
                            "pow_scalar",
                            "power-team-boundary",
                        )
                    });
                }
            }
        }
    }
    items
}

#[cfg(test)]
mod tests;
