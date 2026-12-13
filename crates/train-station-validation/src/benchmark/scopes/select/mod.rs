//! Frozen timing rows for `gather`, `index_select`, `masked_select`,
//! `masked_fill`, `scatter`, `scatter_add` and `masked_scatter`. The index and
//! mask leaves come from `worker::select_leaves`, so the candidate and LibTorch
//! workers read the same bytes. A scatter's source is F32 ones the shape of the
//! index; a masked scatter's is F32 ones the shape of the target.

mod scatter;

use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

pub(super) const DIM0: [u8; 8] = 0i64.to_le_bytes();
pub(super) const DIM1: [u8; 8] = 1i64.to_le_bytes();
pub(super) const FILL: [u8; 4] = (-1.0f32).to_le_bytes();

pub(super) const SERIAL: &[u32] = &[1];
pub(super) const BOTH: &[u32] = &[1, 0];
pub(super) const MILLION: u32 = 1 << 20;

/// One frozen case: sources and data operand shapes, attribute and leaf pattern.
pub(super) struct Row {
    pub(super) name: &'static str,
    pub(super) operation: &'static str,
    pub(super) class: &'static str,
    pub(super) attributes: &'static [u8],
    pub(super) source: (u8, [u32; 3]),
    pub(super) data: (u8, [u32; 3]),
    pub(super) pattern: TimingPattern,
    pub(super) workers: &'static [u32],
}

const ROWS: [Row; 25] = [
    row(
        "gather-tiny64",
        "gather",
        "tiny",
        &DIM0,
        ([64, 1, 1], 1),
        ([64, 1, 1], 1),
        TimingPattern::SelectIndex,
        SERIAL,
    ),
    row(
        "gather-1m",
        "gather",
        "large",
        &DIM0,
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "gather-rows-dim0",
        "gather",
        "embedding",
        &DIM0,
        ([50_000, 256, 1], 2),
        ([4096, 256, 1], 2),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "gather-cols-dim1",
        "gather",
        "embedding",
        &DIM1,
        ([4096, 256, 1], 2),
        ([4096, 128, 1], 2),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "gather-strided",
        "gather",
        "strided",
        &DIM1,
        ([1024, 1024, 1], 2),
        ([1024, 1024, 1], 2),
        TimingPattern::SelectIndexTransposed,
        BOTH,
    ),
    row(
        "gather-dup1000",
        "gather",
        "duplicates",
        &DIM0,
        ([1000, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "index_select-tiny64",
        "index_select",
        "tiny",
        &DIM0,
        ([64, 1, 1], 1),
        ([60, 1, 1], 1),
        TimingPattern::SelectIndex,
        SERIAL,
    ),
    row(
        "index_select-1m",
        "index_select",
        "large",
        &DIM0,
        ([MILLION, 1, 1], 1),
        ([1_000_000, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "index_select-rows-dim0",
        "index_select",
        "embedding",
        &DIM0,
        ([50_000, 256, 1], 2),
        ([4096, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "index_select-cols-dim1",
        "index_select",
        "embedding",
        &DIM1,
        ([50_000, 256, 1], 2),
        ([128, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "index_select-strided",
        "index_select",
        "strided",
        &DIM0,
        ([1024, 1024, 1], 2),
        ([1024, 1, 1], 1),
        TimingPattern::SelectIndexTransposed,
        BOTH,
    ),
    row(
        "index_select-dup1000",
        "index_select",
        "duplicates",
        &DIM0,
        ([1000, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectIndex,
        BOTH,
    ),
    row(
        "masked_select-tiny64",
        "masked_select",
        "tiny",
        &[],
        ([64, 1, 1], 1),
        ([64, 1, 1], 1),
        TimingPattern::SelectMask50,
        SERIAL,
    ),
    row(
        "masked_select-1m-d10",
        "masked_select",
        "large",
        &[],
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask10,
        BOTH,
    ),
    row(
        "masked_select-1m-d50",
        "masked_select",
        "large",
        &[],
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask50,
        BOTH,
    ),
    row(
        "masked_select-1m-d90",
        "masked_select",
        "large",
        &[],
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask90,
        BOTH,
    ),
    row(
        "masked_select-rowmask",
        "masked_select",
        "broadcast",
        &[],
        ([1024, 1024, 1], 2),
        ([1024, 1, 1], 1),
        TimingPattern::SelectMask50,
        BOTH,
    ),
    row(
        "masked_select-rowsource",
        "masked_select",
        "broadcast",
        &[],
        ([1024, 1, 1], 1),
        ([1024, 1024, 1], 2),
        TimingPattern::SelectMask50,
        BOTH,
    ),
    row(
        "masked_select-strided",
        "masked_select",
        "strided",
        &[],
        ([1024, 1024, 1], 2),
        ([1024, 1024, 1], 2),
        TimingPattern::SelectMask50Transposed,
        BOTH,
    ),
    row(
        "masked_fill-tiny64",
        "masked_fill",
        "tiny",
        &FILL,
        ([64, 1, 1], 1),
        ([64, 1, 1], 1),
        TimingPattern::SelectMask50,
        SERIAL,
    ),
    row(
        "masked_fill-1m-d10",
        "masked_fill",
        "large",
        &FILL,
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask10,
        BOTH,
    ),
    row(
        "masked_fill-1m-d50",
        "masked_fill",
        "large",
        &FILL,
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask50,
        BOTH,
    ),
    row(
        "masked_fill-1m-d90",
        "masked_fill",
        "large",
        &FILL,
        ([MILLION, 1, 1], 1),
        ([MILLION, 1, 1], 1),
        TimingPattern::SelectMask90,
        BOTH,
    ),
    row(
        "masked_fill-rowmask",
        "masked_fill",
        "broadcast",
        &FILL,
        ([1024, 1024, 1], 2),
        ([1024, 1, 1], 1),
        TimingPattern::SelectMask50,
        BOTH,
    ),
    row(
        "masked_fill-strided",
        "masked_fill",
        "strided",
        &FILL,
        ([1024, 1024, 1], 2),
        ([1024, 1024, 1], 2),
        TimingPattern::SelectMask50Transposed,
        BOTH,
    ),
];

#[allow(clippy::too_many_arguments)]
pub(super) const fn row(
    name: &'static str,
    operation: &'static str,
    class: &'static str,
    attributes: &'static [u8],
    source: ([u32; 3], u8),
    data: ([u32; 3], u8),
    pattern: TimingPattern,
    workers: &'static [u32],
) -> Row {
    Row {
        name,
        operation,
        class,
        attributes,
        source: (source.1, source.0),
        data: (data.1, data.0),
        pattern,
        workers,
    }
}

/// Forward rows for every case and gradient rows for the source of each (the target
/// and the source of a scatter). The index and mask carry no gradient.
pub(super) fn select_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for row in ROWS.iter().chain(&scatter::ROWS) {
        for scope in scopes {
            if !matches!(
                scope,
                TimingScope::ForwardWarm | TimingScope::ForwardBackward | TimingScope::BackwardOnly
            ) {
                continue;
            }
            for &workers in row.workers {
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    scope: *scope,
                    workers,
                    rank_a: row.source.0,
                    dims_a: row.source.1,
                    rank_b: row.data.0,
                    dims_b: row.data.1,
                    attributes: row.attributes,
                    tracking: if matches!(
                        row.operation,
                        "scatter" | "scatter_add" | "masked_scatter"
                    ) {
                        // The target and the source; the index or mask never has a gradient.
                        0b101
                    } else {
                        1
                    },
                    pattern: row.pattern,
                    ..WorkItem::base(format!("{}-{grant}", row.name), row.operation, row.class)
                });
            }
        }
    }
    items
}

impl WorkItem {
    /// `(rank, dims)` of every operand: the pair of shapes, plus the source a
    /// scatter derives from them.
    pub(in crate::benchmark) fn operands(&self) -> Vec<(u8, [u32; 3])> {
        let (first, second) = ((self.rank_a, self.dims_a), (self.rank_b, self.dims_b));
        if self.exact.is_some() {
            vec![first, second, first]
        } else if crate::worker::training_timing::handles(self.operation) {
            let ticket = crate::worker::TimingTicket::new(self.scope, 1, self.workers)
                .with_shape(first, second);
            crate::worker::training_timing::leaves(self.operation, self.attributes, ticket)
                .expect("frozen training timing shape grammar")
                .into_iter()
                .map(|(shape, _)| {
                    let mut dimensions = [1; 3];
                    for (axis, &dimension) in shape.iter().enumerate() {
                        dimensions[axis] = dimension as u32;
                    }
                    (shape.len() as u8, dimensions)
                })
                .collect()
        } else if self.pattern.is_select() {
            crate::worker::operand_shapes(self.operation, first, second)
        } else {
            [first, second]
                .into_iter()
                .filter(|(rank, _)| *rank > 0)
                .collect()
        }
    }
}
