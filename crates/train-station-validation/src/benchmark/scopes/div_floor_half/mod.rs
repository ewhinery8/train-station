//! Frozen finite F16/BF16 `div_floor` request census. The rows are opt-in and native-only: the
//! candidate served no half `div_floor` when they were frozen; it serves every row now,
//! but no row here is a candidate sample or a ratio before an acceptance run. They
//! stay outside the default schedule and beside the frozen F32/F64/integer/mixed floor rows,
//! whose identities and bytes they never touch.
//!
//! Operand values are the frozen varied `Fmod` panel narrowed per operand dtype (finite dividends,
//! finite non-zero divisors); the zero, nonfinite, tie and special cells of the independent oracle
//! stay in the untimed validation. A row names the half, both operand dtypes (the operand's
//! original dtype is what a single-element divisor reads), a layout, a count, one or four workers
//! and a tracking mask (`0` forward; backward masks name only floating operands). Transposed and
//! offset views are forward-only because the finite-backward clock tracks plain leaves.

use super::WorkItem;
use crate::benchmark::timing::literal::{Literal, Pattern};
use crate::worker::{TimingPattern, TimingScope};

pub(super) const COUNTS: [u32; 2] = [17, 65_537];
pub(super) const WORKER_COUNTS: [u32; 2] = [1, 4];
/// The divisor cycle element of a `[1]` divisor: `-5` of the varied panel.
const SINGLE_DIVISOR_PHASE: usize = 3;

pub(super) type Shape = (u8, [u32; 3]);

/// One operand layout pair and how its operands are stored.
pub(super) struct Layout {
    pub(super) name: &'static str,
    pub(super) operands: fn(u32) -> [Shape; 2],
    pub(super) storage: Storage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Storage {
    Plain,
    Offset,
    Transposed,
}

pub(super) const LAYOUTS: [Layout; 9] = [
    Layout {
        name: "vv",
        operands: |count| [(1, [count, 1, 1]), (1, [count, 1, 1])],
        storage: Storage::Plain,
    },
    Layout {
        name: "v1",
        operands: |count| [(1, [count, 1, 1]), (1, [1; 3])],
        storage: Storage::Plain,
    },
    Layout {
        name: "1v",
        operands: |count| [(1, [1; 3]), (1, [count, 1, 1])],
        storage: Storage::Plain,
    },
    Layout {
        name: "vz",
        operands: |count| [(1, [count, 1, 1]), (0, [1; 3])],
        storage: Storage::Plain,
    },
    Layout {
        name: "zv",
        operands: |count| [(0, [1; 3]), (1, [count, 1, 1])],
        storage: Storage::Plain,
    },
    Layout {
        name: "row",
        operands: |count| [(2, [3, 1, 1]), (2, [1, count, 1])],
        storage: Storage::Plain,
    },
    Layout {
        name: "column",
        operands: |count| [(2, [1, count, 1]), (2, [3, 1, 1])],
        storage: Storage::Plain,
    },
    Layout {
        name: "offset",
        operands: |count| [(1, [count, 1, 1]), (1, [count, 1, 1])],
        storage: Storage::Offset,
    },
    Layout {
        name: "transposed",
        operands: |count| [(2, [count, 3, 1]), (2, [count, 3, 1])],
        storage: Storage::Transposed,
    },
];

/// Operand dtype pairs of a result half: both operands the half, an integer or Bool operand beside
/// it, a wider float beside it (the original-scalar divisor under a rank-zero layout) and, once,
/// the two halves together.
pub(super) fn dtype_pairs(half: &'static str) -> Vec<[&'static str; 2]> {
    let mut pairs = vec![[half, half]];
    for other in ["i32", "bool", "f32", "f64"] {
        pairs.push([other, half]);
        pairs.push([half, other]);
    }
    if half == "f16" {
        pairs.push(["bf16", "f16"]);
        pairs.push(["f16", "bf16"]);
    }
    pairs
}

fn is_float(dtype: &str) -> bool {
    matches!(dtype, "f16" | "bf16" | "f32" | "f64")
}

/// The tracking masks of one pair: every non-empty subset of its floating operands.
pub(super) fn masks(dtypes: [&str; 2]) -> Vec<u8> {
    let floating = u8::from(is_float(dtypes[0])) | u8::from(is_float(dtypes[1])) << 1;
    (1..=3).filter(|mask| mask & !floating == 0).collect()
}

pub(super) fn grid() -> Vec<WorkItem> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        for dtypes in dtype_pairs(half) {
            for layout in &LAYOUTS {
                for count in COUNTS {
                    rows.extend(forward_and_backward_rows(dtypes, layout, count));
                }
            }
        }
    }
    rows
}

fn forward_and_backward_rows(
    dtypes: [&'static str; 2],
    layout: &Layout,
    count: u32,
) -> Vec<WorkItem> {
    let mut rows = Vec::new();
    let backward_masks = if layout.storage == Storage::Plain {
        masks(dtypes)
    } else {
        Vec::new()
    };
    for tracking in std::iter::once(0).chain(backward_masks) {
        for workers in WORKER_COUNTS {
            rows.push(row(dtypes, (layout, count), (tracking, workers)));
        }
    }
    rows
}

fn row(
    dtypes: [&'static str; 2],
    (layout, count): (&Layout, u32),
    (tracking, workers): (u8, u32),
) -> WorkItem {
    let [left, right] = (layout.operands)(count);
    let single = right.0 == 1 && right.1 == [1; 3];
    let literal = Literal::new(
        dtypes,
        Pattern::Fmod(TimingPattern::FmodVaried),
        if single { SINGLE_DIVISOR_PHASE } else { 0 },
    );
    let clock = if tracking == 0 { "fw" } else { "fb" };
    let grant = if workers == 1 { "serial" } else { "workers4" };

    WorkItem {
        scope: if tracking == 0 {
            TimingScope::ForwardWarm
        } else {
            TimingScope::ForwardBackward
        },
        workers,
        rank_a: left.0,
        dims_a: left.1,
        rank_b: right.0,
        dims_b: right.1,
        tracking,
        literal: Some(match layout.storage {
            Storage::Plain => literal,
            Storage::Offset => literal.offset(),
            Storage::Transposed => literal.transposed(),
        }),
        ..WorkItem::base(
            format!(
                "div_floor-half-{}-{}-{clock}-{}-n{count}-t{tracking}-{grant}",
                dtypes[0], dtypes[1], layout.name
            ),
            "div_floor",
            "div-floor-half-literal",
        )
    }
}

#[cfg(test)]
mod tests;
