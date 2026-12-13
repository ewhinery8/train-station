//! Frozen copy-size and Add bandwidth grids, shared by timing schedules.

use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

mod power_attributes;

mod power_teams;

/// Power lane/tile/team boundaries and irregular-layout controls.
pub(super) fn power_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    const GENERAL: [u8; 4] = 2.5f32.to_le_bytes();
    const SQUARE: [u8; 4] = 2.0f32.to_le_bytes();
    let mut items = Vec::new();
    for operation in ["pow", "pow_scalar"] {
        for numel in [0u32, 1, 7, 8, 9, 1023, 1024, 1025, 8191, 8192, 8193, 65537] {
            for scope in scopes {
                for workers in [1u32, 0] {
                    if workers == 0 && !(8191..=8193).contains(&numel) {
                        continue;
                    }
                    let grant = if workers == 1 { "serial" } else { "pooled" };
                    items.push(WorkItem {
                        scope: *scope,
                        workers,
                        dims_a: [numel, 1, 1],
                        rank_b: u8::from(operation == "pow"),
                        dims_b: [numel, 1, 1],
                        attributes: if operation == "pow_scalar" {
                            &GENERAL
                        } else {
                            &[]
                        },
                        ..WorkItem::base(
                            format!("{operation}-grid-n{numel}-{grant}"),
                            operation,
                            "power-grid",
                        )
                    });
                }
            }
        }
        for scope in scopes {
            if *scope == TimingScope::ForwardWarm {
                items.push(WorkItem {
                    scope: *scope,
                    workers: 1,
                    rank_a: 2,
                    dims_a: [64, 64, 1],
                    rank_b: if operation == "pow" { 2 } else { 0 },
                    dims_b: [64, 64, 1],
                    attributes: if operation == "pow_scalar" {
                        &GENERAL
                    } else {
                        &[]
                    },
                    pattern: TimingPattern::Transposed,
                    ..WorkItem::base(
                        format!("{operation}-transposed64-serial"),
                        operation,
                        "irregular",
                    )
                });
            }
            for numel in [9u32, 65537] {
                if operation != "pow_scalar" {
                    continue;
                }
                items.push(WorkItem {
                    scope: *scope,
                    workers: 1,
                    dims_a: [numel, 1, 1],
                    attributes: &SQUARE,
                    ..WorkItem::base(
                        format!("pow_scalar-square-n{numel}-serial"),
                        "pow_scalar",
                        "power-special",
                    )
                });
            }
        }
    }
    if scopes.contains(&TimingScope::ForwardWarm) {
        items.extend(power_domains());
        items.extend(three_halves_domains());
        items.extend(power_group_boundaries());
    }
    if scopes.contains(&TimingScope::ForwardBackward) {
        items.extend(finite_backward_domains(&["pow", "pow_scalar"]));
    }
    items.extend(power_attributes::rows(scopes));
    items.extend(power_teams::rows(scopes));
    items
}

fn power_group_boundaries() -> Vec<WorkItem> {
    const GENERAL: [u8; 4] = 2.5f32.to_le_bytes();
    let mut items = Vec::new();
    for operation in ["pow", "pow_scalar"] {
        for numel in [15u32, 16, 17, 31, 32, 33] {
            if operation == "pow" && numel >= 31 {
                continue;
            }
            for (name, pattern) in [
                ("unit", TimingPattern::Repeated),
                ("varied", TimingPattern::PowVaried),
            ] {
                items.push(WorkItem {
                    workers: 1,
                    dims_a: [numel, 1, 1],
                    rank_b: u8::from(operation == "pow"),
                    dims_b: [numel, 1, 1],
                    attributes: if operation == "pow_scalar" {
                        &GENERAL
                    } else {
                        &[]
                    },
                    pattern,
                    ..WorkItem::base(
                        format!("{operation}-unroll-{name}-n{numel}-serial"),
                        operation,
                        "power-unroll-boundary",
                    )
                });
            }
        }
    }
    items
}

fn three_halves_domains() -> Vec<WorkItem> {
    const EXPONENT: [u8; 4] = 1.5f32.to_le_bytes();
    let mut items = Vec::new();
    for (name, pattern) in [
        ("unit", TimingPattern::Repeated),
        ("varied", TimingPattern::PowVaried),
        ("range", TimingPattern::PowRange),
        ("special", TimingPattern::PowSpecial),
    ] {
        for numel in [9u32, 32, 33, 65537, 3_211_264] {
            if name != "unit" && [32, 33].contains(&numel)
                || matches!(name, "range" | "special") && numel == 3_211_264
            {
                continue;
            }
            for workers in [1u32, 0] {
                if workers == 0 && numel != 3_211_264 {
                    continue;
                }
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    workers,
                    dims_a: [numel, 1, 1],
                    attributes: &EXPONENT,
                    pattern,
                    ..WorkItem::base(
                        format!("pow_scalar-three-halves-{name}-n{numel}-{grant}"),
                        "pow_scalar",
                        "power-selected-chain",
                    )
                });
            }
        }
    }
    items
}

fn power_domains() -> Vec<WorkItem> {
    const GENERAL: [u8; 4] = 2.5f32.to_le_bytes();
    let mut items = Vec::new();
    for operation in ["pow", "pow_scalar"] {
        for (name, pattern) in [
            ("varied", TimingPattern::PowVaried),
            ("integer", TimingPattern::PowInteger),
            ("range", TimingPattern::PowRange),
            ("special", TimingPattern::PowSpecial),
        ] {
            for numel in [9u32, 65537, 3_211_264] {
                if numel == 3_211_264 && name != "varied" {
                    continue;
                }
                for workers in [1u32, 0] {
                    if workers == 0 && numel != 3_211_264 {
                        continue;
                    }
                    let grant = if workers == 1 { "serial" } else { "pooled" };
                    items.push(WorkItem {
                        workers,
                        dims_a: [numel, 1, 1],
                        rank_b: u8::from(operation == "pow"),
                        dims_b: [numel, 1, 1],
                        attributes: if operation == "pow_scalar" {
                            &GENERAL
                        } else {
                            &[]
                        },
                        pattern,
                        ..WorkItem::base(
                            format!("{operation}-{name}-n{numel}-{grant}"),
                            operation,
                            "power-domain",
                        )
                    });
                }
            }
        }
    }
    items
}

/// Frozen fmod lane/team boundaries, numeric domains, and live layouts.
pub(super) fn fmod_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for numel in [
        0u32, 1, 7, 8, 9, 1025, 8191, 8192, 8193, 65537, 1_048_577, 16_777_216,
    ] {
        for scope in scopes {
            // Five 64MiB backing blocks exceed the default 256MiB cap. The odd
            // backward size rounds to five 40MiB blocks; keep 16M forward.
            let numel = if numel == 16_777_216
                && matches!(
                    scope,
                    TimingScope::ForwardBackward
                        | TimingScope::BackwardOnly
                        | TimingScope::RetainedBackward
                ) {
                8_388_609
            } else {
                numel
            };
            for workers in [1u32, 0] {
                if workers == 0 && !(8191..=8193).contains(&numel) && numel < 1_048_577 {
                    continue;
                }
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    scope: *scope,
                    workers,
                    dims_a: [numel, 1, 1],
                    rank_b: 1,
                    dims_b: [numel, 1, 1],
                    ..WorkItem::base(format!("fmod-grid-n{numel}-{grant}"), "fmod", "fmod-grid")
                });
            }
        }
    }
    if scopes.contains(&TimingScope::ForwardWarm) {
        fmod_domain_rows(&mut items);
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [64, 64, 1],
            rank_b: 2,
            dims_b: [64, 64, 1],
            pattern: TimingPattern::Transposed,
            ..WorkItem::base("fmod-transposed64-serial".into(), "fmod", "irregular")
        });
    }
    for (name, rank, left, right) in [
        ("row", 2, [64, 1025, 1], [1, 1025, 1]),
        ("splat", 1, [65537, 1, 1], [1, 1, 1]),
        ("general", 3, [64, 1, 7], [1, 65, 7]),
    ] {
        for scope in scopes {
            for pattern in [TimingPattern::Repeated, TimingPattern::FmodVaried] {
                if pattern != TimingPattern::Repeated && *scope != TimingScope::ForwardWarm {
                    continue;
                }
                items.push(WorkItem {
                    scope: *scope,
                    workers: 1,
                    rank_a: rank,
                    dims_a: left,
                    rank_b: rank,
                    dims_b: right,
                    pattern,
                    ..WorkItem::base(
                        format!("fmod-{name}-{pattern:?}-serial"),
                        "fmod",
                        "fmod-irregular",
                    )
                });
            }
        }
    }
    if scopes.contains(&TimingScope::ForwardBackward) {
        items.extend(finite_backward_domains(&["fmod"]));
    }
    items
}

fn fmod_domain_rows(items: &mut Vec<WorkItem>) {
    for pattern in [
        TimingPattern::FmodVaried,
        TimingPattern::FmodHuge,
        TimingPattern::FmodMixed8,
        TimingPattern::FmodMixed128,
        TimingPattern::FmodSubnormal,
        TimingPattern::FmodSpecial,
    ] {
        for numel in [9u32, 65537] {
            items.push(WorkItem {
                workers: 1,
                dims_a: [numel, 1, 1],
                rank_b: 1,
                dims_b: [numel, 1, 1],
                pattern,
                ..WorkItem::base(
                    format!("fmod-domain-{pattern:?}-n{numel}-serial"),
                    "fmod",
                    "fmod-domain",
                )
            });
        }
    }
    for workers in [1u32, 0] {
        let grant = if workers == 1 { "serial" } else { "pooled" };
        items.push(WorkItem {
            workers,
            dims_a: [3_211_264, 1, 1],
            rank_b: 1,
            dims_b: [3_211_264, 1, 1],
            pattern: TimingPattern::FmodVaried,
            ..WorkItem::base(
                format!("fmod-domain-FmodVaried-large-{grant}"),
                "fmod",
                "fmod-domain",
            )
        });
    }
}

/// Copy crossover, odd tails, cache residency, and beyond-cache controls.
pub(super) fn copy_size_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for numel in [
        16_384u32, 65_536, 262_144, 1_048_575, 1_048_576, 1_048_577, 16_777_216,
    ] {
        for scope in scopes {
            for workers in [1u32, 0] {
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    scope: *scope,
                    workers,
                    dims_a: [numel, 1, 1],
                    rank_b: 1,
                    dims_b: [numel, 1, 1],
                    ..WorkItem::base(format!("copy-grid-n{numel}-{grant}"), "copy", "copy-grid")
                });
            }
        }
    }
    items
}

/// Same-shape binary add at \(n \ge 2^{22}\) for bandwidth evidence.
pub(super) fn add_bandwidth_grid() -> Vec<WorkItem> {
    const NUMEL: u32 = 1 << 22;
    let mut items = Vec::new();
    for workers in [1u32, 0] {
        let grant = if workers == 1 { "serial" } else { "pooled" };
        items.push(WorkItem {
            workers,
            dims_a: [NUMEL, 1, 1],
            rank_b: 1,
            dims_b: [NUMEL, 1, 1],
            ..WorkItem::base(format!("add-n{NUMEL}-{grant}"), "add", "bandwidth")
        });
    }
    items
}

/// Finite nonuniform backward controls, separate from frozen forward IDs.
fn finite_backward_domains(operations: &[&'static str]) -> Vec<WorkItem> {
    const GENERAL: [u8; 4] = 2.5f32.to_le_bytes();
    let mut items = Vec::new();
    for &operation in operations {
        for numel in [9u32, 65537, 3_211_264] {
            for workers in [1u32, 0] {
                if workers == 0 && numel != 3_211_264 {
                    continue;
                }
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    scope: TimingScope::ForwardBackward,
                    workers,
                    dims_a: [numel, 1, 1],
                    rank_b: u8::from(operation != "pow_scalar"),
                    dims_b: [numel, 1, 1],
                    attributes: if operation == "pow_scalar" {
                        &GENERAL
                    } else {
                        &[]
                    },
                    pattern: if operation == "fmod" {
                        TimingPattern::FmodVaried
                    } else {
                        TimingPattern::PowVaried
                    },
                    ..WorkItem::base(
                        format!("{operation}-varied-fb-n{numel}-{grant}"),
                        operation,
                        "finite-backward-domain",
                    )
                });
            }
        }
    }
    items
}
