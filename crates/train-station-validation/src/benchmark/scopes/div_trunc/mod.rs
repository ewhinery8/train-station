//! Frozen literal `div_trunc` timing rows for the F32, F64 and I32 incumbent.
//!
//! Every row names its operand dtypes, value pattern and divisor class, so the clock times the
//! operands it declares rather than `1 / 1`. The generated-fixture I32 row `div_trunc_int` in
//! `integer` keeps its own name and clock; these rows are the matched literal twins.
use super::WorkItem;
use crate::benchmark::timing::literal::{DivisorClass, Literal, Pattern};
use crate::worker::TimingScope;

const DTYPES: [&str; 3] = ["f32", "f64", "i32"];
const WORKER_COUNTS: [u32; 2] = [1, 4];
const ALL_PATTERNS: [Pattern; 3] = [Pattern::Varied, Pattern::Mixed, Pattern::Special];
const MIXED_ONLY: [Pattern; 1] = [Pattern::Mixed];
/// Class B divisor phase: a non-trivial element of every pattern's divisor cycle (never `±1`).
const SINGLE_DIVISOR_PHASE: usize = 3;

/// One frozen operand layout: dividend and divisor shapes, their storage and the patterns timed.
struct Layout {
    name: &'static str,
    left: (u8, [u32; 3]),
    right: (u8, [u32; 3]),
    strided: bool,
    patterns: &'static [Pattern],
}

const fn contiguous(name: &'static str, count: u32, vector_divisor: bool) -> Layout {
    Layout {
        name,
        left: (1, [count, 1, 1]),
        right: (1, [if vector_divisor { count } else { 1 }, 1, 1]),
        strided: false,
        patterns: &ALL_PATTERNS,
    }
}

const LAYOUTS: [Layout; 8] = [
    contiguous("n9", 9, true),
    contiguous("n9", 9, false),
    contiguous("n65537", 65537, true),
    contiguous("n65537", 65537, false),
    Layout {
        name: "bcast-row",
        left: (2, [64, 1025, 1]),
        right: (2, [1, 1025, 1]),
        strided: false,
        patterns: &MIXED_ONLY,
    },
    Layout {
        name: "bcast-column",
        left: (2, [64, 1025, 1]),
        right: (2, [64, 1, 1]),
        strided: false,
        patterns: &MIXED_ONLY,
    },
    Layout {
        name: "transposed64",
        left: (2, [64, 64, 1]),
        right: (2, [64, 64, 1]),
        strided: true,
        patterns: &MIXED_ONLY,
    },
    Layout {
        name: "transposed64",
        left: (2, [64, 64, 1]),
        right: (1, [1, 1, 1]),
        strided: true,
        patterns: &MIXED_ONLY,
    },
];

/// The forward-warm `div_trunc` literal rows at one and four workers, tracking 0.
pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    if !scopes.contains(&TimingScope::ForwardWarm) {
        return Vec::new();
    }
    let mut items = Vec::new();
    for dtype in DTYPES {
        for layout in &LAYOUTS {
            for &pattern in layout.patterns {
                for workers in WORKER_COUNTS {
                    items.push(row(dtype, layout, (pattern, workers)));
                }
            }
        }
    }
    items
}

fn row(dtype: &'static str, layout: &Layout, (pattern, workers): (Pattern, u32)) -> WorkItem {
    let mut item = WorkItem {
        workers,
        rank_a: layout.left.0,
        dims_a: layout.left.1,
        rank_b: layout.right.0,
        dims_b: layout.right.1,
        tracking: 0,
        ..WorkItem::base(String::new(), "div_trunc", "div-trunc-literal")
    };
    let class = DivisorClass::of(&item);
    let phase = if class == DivisorClass::Single {
        SINGLE_DIVISOR_PHASE
    } else {
        0
    };
    let literal = Literal::new([dtype, dtype], pattern, phase);
    item.literal = Some(if layout.strided {
        literal.transposed()
    } else {
        literal
    });
    let class_letter = if class == DivisorClass::Single {
        "b"
    } else {
        "a"
    };
    let grant = if workers == 1 { "serial" } else { "workers4" };
    item.case_id = format!(
        "div_trunc-{dtype}-{class_letter}-{}-{}-{grant}",
        layout.name,
        format!("{pattern:?}").to_lowercase()
    );
    item
}

#[cfg(test)]
mod tests;
