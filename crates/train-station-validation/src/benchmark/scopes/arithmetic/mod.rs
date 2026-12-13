//! Frozen same-dtype literal rows for `add`, `sub`, `mul` and true `div`.
//!
//! Generated F32, F64 and `_int` family rows keep their case ids, empty fixtures and tracking.
//! These rows are a new clock lineage: a fixture of one dtype on both operands, tracking 0 on
//! `ForwardWarm` and tracking 3 on `ForwardBackward`. They do not redefine a paired id.
//!
//! The shapes are the frozen small vector, the 65,537 contiguous vector, a row and a column
//! broadcast, and a transposed view, in class A (vector second operand) and class B (one-element
//! second operand), at one and four workers. One `Varied` pattern keeps every divisor finite and
//! non-zero. A transposed view is forward-only. An I32 pair has derivative order 0, so it is
//! forward-only too; F32, F64, F16 and BF16 have both clocks.

use super::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal, Pattern};
use crate::worker::TimingScope;

const OPERATIONS: [&str; 4] = ["add", "sub", "mul", "div"];
const DTYPES: [&str; 5] = ["f32", "f64", "i32", "f16", "bf16"];
const WORKER_COUNTS: [u32; 2] = [1, 4];
/// Class B phase: a non-trivial element of the varied cycle (never `±1` or `0`).
const SINGLE_PHASE: usize = 3;

struct Layout {
    name: &'static str,
    class: DivisorClass,
    left: (u8, [u32; 3]),
    right: (u8, [u32; 3]),
    strided: bool,
    backward: bool,
}

const LAYOUTS: [Layout; 8] = [
    Layout {
        name: "n9",
        class: DivisorClass::Vector,
        left: (1, [9, 1, 1]),
        right: (1, [9, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "n9",
        class: DivisorClass::Single,
        left: (1, [9, 1, 1]),
        right: (1, [1, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "n65537",
        class: DivisorClass::Vector,
        left: (1, [65537, 1, 1]),
        right: (1, [65537, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "n65537",
        class: DivisorClass::Single,
        left: (1, [65537, 1, 1]),
        right: (1, [1, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "bcast-row",
        class: DivisorClass::Vector,
        left: (2, [64, 1025, 1]),
        right: (2, [1, 1025, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "bcast-column",
        class: DivisorClass::Vector,
        left: (2, [64, 1025, 1]),
        right: (2, [64, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "transposed64",
        class: DivisorClass::Vector,
        left: (2, [64, 64, 1]),
        right: (2, [64, 64, 1]),
        strided: true,
        backward: false,
    },
    Layout {
        name: "transposed64",
        class: DivisorClass::Single,
        left: (2, [64, 64, 1]),
        right: (1, [1, 1, 1]),
        strided: true,
        backward: false,
    },
];

const fn differentiable(dtype: &str) -> bool {
    matches!(dtype.as_bytes(), b"f32" | b"f64" | b"f16" | b"bf16")
}

/// The same-dtype literal rows of the requested scopes, forward then finite backward.
pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        if !scopes.contains(&scope) {
            continue;
        }
        let backward = scope == TimingScope::ForwardBackward;
        for operation in OPERATIONS {
            for dtype in DTYPES {
                if backward && !differentiable(dtype) {
                    continue;
                }
                for layout in &LAYOUTS {
                    if backward && !layout.backward {
                        continue;
                    }
                    for workers in WORKER_COUNTS {
                        items.push(row((operation, dtype, layout), scope, workers));
                    }
                }
            }
        }
    }
    items
}

fn row(
    (operation, dtype, layout): (&'static str, &'static str, &Layout),
    scope: TimingScope,
    workers: u32,
) -> WorkItem {
    let backward = scope == TimingScope::ForwardBackward;
    let phase = if layout.class == DivisorClass::Single {
        SINGLE_PHASE
    } else {
        0
    };
    let literal = Literal::new([dtype, dtype], Pattern::Varied, phase);
    let grant = if workers == 1 { "serial" } else { "workers4" };
    let clock = if backward { "fb" } else { "fw" };
    let class = if layout.class == DivisorClass::Single {
        "b"
    } else {
        "a"
    };
    WorkItem {
        scope,
        workers,
        rank_a: layout.left.0,
        dims_a: layout.left.1,
        rank_b: layout.right.0,
        dims_b: layout.right.1,
        tracking: if backward { 3 } else { 0 },
        literal: Some(if layout.strided {
            literal.transposed()
        } else {
            literal
        }),
        ..WorkItem::base(
            format!(
                "{operation}-{dtype}-{class}-{}-varied-{clock}-{grant}",
                layout.name
            ),
            operation,
            "arithmetic-literal",
        )
    }
}

#[cfg(test)]
mod tests;
