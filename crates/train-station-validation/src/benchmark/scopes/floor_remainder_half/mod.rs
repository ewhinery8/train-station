//! Frozen finite F16/BF16 floor `remainder` request census. The rows are opt-in and native-only:
//! the candidate produces every row's result dtype (it once refused the half-result rows
//! when this census was frozen), but no row here is a candidate sample or a ratio before
//! the baselines. They stay outside the default schedule and beside the frozen F32/F64 and
//! integer `remainder` rows and the `fmod`, `div_floor` and `div_trunc` families, whose
//! identities and bytes they never touch.
//!
//! The grid shape is the half `div_floor` grid: the same operand layouts, counts, worker budgets
//! and finite tracking masks, so each half and operand-dtype pair has 36 forward rows and every
//! plain layout adds its backward rows (offset and transposed views are forward-only because the
//! finite-backward clock tracks plain leaves). Two facts differ from `div_floor`: there is no
//! single-element-divisor lane, so every divisor starts at panel element zero and a `[1]`
//! divisor is an ordinary broadcast operand, and the iterator narrows a rank-zero wider operand
//! to the half first, so the fixture keeps the operand's original dtype while the expectation
//! reads its half conversion.

use super::WorkItem;
use super::div_floor_half::{COUNTS, LAYOUTS, Layout, Storage, WORKER_COUNTS, dtype_pairs, masks};
use crate::benchmark::timing::literal::{Literal, Pattern};
use crate::worker::{TimingPattern, TimingScope};

pub(in crate::benchmark) fn grid() -> Vec<WorkItem> {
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
    let literal = Literal::new(dtypes, Pattern::Fmod(TimingPattern::FmodVaried), 0);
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
                "remainder-half-{}-{}-{clock}-{}-n{count}-t{tracking}-{grant}",
                dtypes[0], dtypes[1], layout.name
            ),
            "remainder",
            "remainder-half-literal",
        )
    }
}

#[cfg(test)]
mod tests;
