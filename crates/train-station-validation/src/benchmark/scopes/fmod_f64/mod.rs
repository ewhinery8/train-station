//! Frozen literal F64 `fmod` timing rows for the incumbent forward and finite-backward clocks,
//! and the same rows for the floor `remainder` and `div_floor`, which have no generated twin and
//! so also time F32, plus the `remainder` forward-only integer twins (I8, U8, I16, I32, I64: the widths native `at::remainder`
//! answers).
//!
//! The F32 `fmod` rows keep their generated fixtures (tracking 3, empty fixture) in
//! `grids`. These rows are their matched F64 twins: each names two F64 operands narrowed
//! from the frozen `Fmod*` panels, so the clock times the operands it declares. Forward rows
//! (`ForwardWarm`, tracking 0) cover the frozen 9 and 65,537 contiguous sizes under all six panels
//! and the row, splat, general and transposed layouts under the varied panel. Finite-backward rows
//! (`ForwardBackward`, tracking 3) use the varied panel only (every divisor finite and non-zero, so
//! every gradient is finite) on plain operands; the transposed view stays forward-only. Both
//! use one and four workers. The 3,211,264-element size is left to the optimized-run rows,
//! which own the memory caps.
use super::WorkItem;
use crate::benchmark::timing::literal::{Literal, Pattern};
use crate::worker::{TimingPattern, TimingScope};

const WORKER_COUNTS: [u32; 2] = [1, 4];
/// The divisor cycle element of the splat row: `-5` of the varied panel, never `0` or `±1`.
const SINGLE_DIVISOR_PHASE: usize = 3;

const PANELS: [(&str, TimingPattern); 6] = [
    ("varied", TimingPattern::FmodVaried),
    ("huge", TimingPattern::FmodHuge),
    ("mixed8", TimingPattern::FmodMixed8),
    ("mixed128", TimingPattern::FmodMixed128),
    ("subnormal", TimingPattern::FmodSubnormal),
    ("special", TimingPattern::FmodSpecial),
];

/// One frozen operand layout: dividend and divisor shapes and their storage.
struct Layout {
    name: &'static str,
    left: (u8, [u32; 3]),
    right: (u8, [u32; 3]),
    strided: bool,
    backward: bool,
}

const fn contiguous(name: &'static str, count: u32) -> Layout {
    Layout {
        name,
        left: (1, [count, 1, 1]),
        right: (1, [count, 1, 1]),
        strided: false,
        backward: true,
    }
}

/// The two sizes that carry all six panels.
const SIZES: [Layout; 2] = [contiguous("n9", 9), contiguous("n65537", 65537)];

/// The broadcast and strided layouts, timed under the varied panel.
const LAYOUTS: [Layout; 4] = [
    Layout {
        name: "row",
        left: (2, [64, 1025, 1]),
        right: (2, [1, 1025, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "splat",
        left: (1, [65537, 1, 1]),
        right: (1, [1, 1, 1]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "general",
        left: (3, [64, 1, 7]),
        right: (3, [1, 65, 7]),
        strided: false,
        backward: true,
    },
    Layout {
        name: "transposed64",
        left: (2, [64, 64, 1]),
        right: (2, [64, 64, 1]),
        strided: true,
        backward: false,
    },
];

/// The operation, operand dtype and identity names of one literal row family.
#[derive(Clone, Copy)]
struct Family {
    operation: &'static str,
    dtype: &'static str,
    class_name: &'static str,
}

/// The frozen F64 `fmod` rows, which keep their case identifiers byte for byte.
const FMOD_F64: Family = Family {
    operation: "fmod",
    dtype: "f64",
    class_name: "fmod-f64-literal",
};

const REMAINDER_F32: Family = Family {
    operation: "remainder",
    dtype: "f32",
    class_name: "remainder-f32-literal",
};

const REMAINDER_F64: Family = Family {
    operation: "remainder",
    dtype: "f64",
    class_name: "remainder-f64-literal",
};

const DIV_FLOOR_F32: Family = Family {
    operation: "div_floor",
    dtype: "f32",
    class_name: "div_floor-f32-literal",
};

const DIV_FLOOR_F64: Family = Family {
    operation: "div_floor",
    dtype: "f64",
    class_name: "div_floor-f64-literal",
};

/// The integer `remainder` rows, one family per dtype native `at::remainder` answers (it has no
/// Bool or unsigned 16/32/64-bit kernel, so those rows would have no native clock). An integer
/// operand has no derivative order, so these rows are forward-only.
const REMAINDER_INTEGERS: [Family; 5] = [
    Family {
        operation: "remainder",
        dtype: "i8",
        class_name: "remainder-i8-literal",
    },
    Family {
        operation: "remainder",
        dtype: "u8",
        class_name: "remainder-u8-literal",
    },
    Family {
        operation: "remainder",
        dtype: "i16",
        class_name: "remainder-i16-literal",
    },
    Family {
        operation: "remainder",
        dtype: "i32",
        class_name: "remainder-i32-literal",
    },
    Family {
        operation: "remainder",
        dtype: "i64",
        class_name: "remainder-i64-literal",
    },
];

/// The F64 `fmod` literal rows of the requested scopes, in schedule order.
pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    rows(FMOD_F64, scopes)
}

/// The floor `remainder` literal rows (F32 then F64) of the requested scopes.
pub(super) fn remainder_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = rows(REMAINDER_F32, scopes);
    items.extend(rows(REMAINDER_F64, scopes));
    items
}

/// The `div_floor` literal rows (F32 then F64) of the requested scopes.
pub(super) fn div_floor_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = rows(DIV_FLOOR_F32, scopes);
    items.extend(rows(DIV_FLOOR_F64, scopes));
    items
}

/// The integer `remainder` literal rows of the requested scopes: forward only, one dtype after
/// another in the order of [`REMAINDER_INTEGERS`].
pub(super) fn remainder_integer_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    if !scopes.contains(&TimingScope::ForwardWarm) {
        return Vec::new();
    }
    REMAINDER_INTEGERS
        .iter()
        .flat_map(|&family| rows(family, &[TimingScope::ForwardWarm]))
        .collect()
}

fn rows(family: Family, scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        if !scopes.contains(&scope) {
            continue;
        }
        let backward = scope == TimingScope::ForwardBackward;
        for layout in SIZES.iter().chain(&LAYOUTS) {
            if backward && !layout.backward {
                continue;
            }
            let carries_every_panel = SIZES.iter().any(|size| size.name == layout.name);
            for &(name, panel) in &PANELS {
                if panel != TimingPattern::FmodVaried && (backward || !carries_every_panel) {
                    continue;
                }
                for workers in WORKER_COUNTS {
                    items.push(row(family, (scope, layout), (name, panel, workers)));
                }
            }
        }
    }
    items
}

fn row(
    family: Family,
    (scope, layout): (TimingScope, &Layout),
    (name, panel, workers): (&str, TimingPattern, u32),
) -> WorkItem {
    let backward = scope == TimingScope::ForwardBackward;
    let single = layout.right.1 == [1, 1, 1] && layout.right.0 == 1;
    let literal = Literal::new(
        [family.dtype; 2],
        Pattern::Fmod(panel),
        if single { SINGLE_DIVISOR_PHASE } else { 0 },
    );
    let grant = if workers == 1 { "serial" } else { "workers4" };
    let clock = if backward { "fb" } else { "fw" };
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
                "{}-{}-{clock}-{}-{name}-{grant}",
                family.operation, family.dtype, layout.name
            ),
            family.operation,
            family.class_name,
        )
    }
}

#[cfg(test)]
mod tests;
