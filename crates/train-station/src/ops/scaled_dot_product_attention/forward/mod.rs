//! The fused forward of one group of query rows: scores, masks, softmax and the value
//! product one key leaf at a time, with the leaves combined on the level stack.
//!
//! An excluded pair (a clear Boolean mask element, a `-inf` float mask element, a key
//! beyond its query under the causal rule) takes no part in its row. Its score is set to
//! `-inf`, so its probability is `+0.0` and its value enters the product as a zero factor:
//! a finite value then leaves every chain as it was, and a value that is not finite turns
//! its chain into a NaN that nothing later absorbs. A row that publishes a NaN is therefore
//! computed again one pair at a time, without the excluded pairs (`exact`), whether its NaN
//! came from the data that take part or from a value that does not. Finite operands never
//! take that path.
//!
//! No product publishes its NaNs in the Matmul form: every published output and statistic
//! takes `f32::NAN` for any NaN, so a chain's NaN payload is never observed.

mod exact;

use super::kernels::pack::{Rows, gathered_rows, scaled_rows, scaled_transposed};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::softmax_avx2;
use super::masks::{MaskRows, apply_causal, apply_mask};
use super::shape::Matrix;
use super::softmax::{self, LeafStatistics, Tile};
use super::stack::{Block, Levels, Published, publish};
use super::tiles::{self, CROSSED_ROWS, Contraction, Layout};
use crate::ops::matmul::chain::{self, ChainBlocking, ChainProduct};
use crate::ops::shared::canonical::{BLOCK, LANES};
use crate::ops::shared::simd::Isa;

/// Query rows of one group: the unit of the causal horizon, by absolute query index.
pub(super) const GROUP: usize = 16;

const ELEMENT: isize = size_of::<f32>() as isize;

/// What one call fixes for every batch matrix.
#[derive(Clone, Copy)]
pub(super) struct Call {
    pub(super) queries: usize,
    pub(super) keys: usize,
    pub(super) depth: usize,
    pub(super) values: usize,
    pub(super) causal: bool,
    /// The scale as one F32, applied to the queries only.
    pub(super) scale: f32,
    pub(super) isa: Option<Isa>,
    /// Blocking of the products, from the schedule's tile fields.
    pub(super) blocking: ChainBlocking,
    /// Whether the keys and values of the whole call exceed one worker's second-level cache,
    /// so a batch matrix's keys are no longer near when its turn comes.
    pub(super) distant: bool,
}

impl Call {
    /// Groups of query rows in one batch matrix.
    #[inline]
    pub(super) const fn groups(&self) -> usize {
        self.queries.div_ceil(GROUP)
    }

    /// Levels the leaf stack of one row can reach.
    #[inline]
    pub(super) const fn levels(&self) -> usize {
        let leaves = self.keys.div_ceil(BLOCK);
        (if leaves == 0 { 1 } else { leaves }).ilog2() as usize + 1
    }

    /// Whether the call runs the AVX2+FMA kernels.
    #[inline]
    pub(super) const fn vector(&self) -> bool {
        cfg!(any(target_arch = "x86", target_arch = "x86_64"))
            && matches!(self.isa, Some(Isa::Avx2 | Isa::Avx512))
    }

    /// Lanes per key of a key-major tile of `rows` group rows: the rows, padded to whole
    /// vectors on a vector ISA so no product or pass takes a partial vector of rows.
    #[inline]
    pub(super) const fn lanes(&self, rows: usize) -> usize {
        if self.vector() {
            rows.next_multiple_of(8)
        } else {
            rows
        }
    }

    /// Whether a group of `rows` rows can take its tiles from row-major leaf rows
    /// transposed in registers.
    #[inline]
    pub(super) const fn crosses(&self, rows: usize) -> bool {
        self.vector() && rows <= CROSSED_ROWS && self.depth != 0
    }

    /// The keys a group reads: every key, or the keys below its causal horizon.
    #[inline]
    pub(super) const fn horizon(&self, group: usize) -> usize {
        if self.causal && (group + 1) * GROUP < self.keys {
            (group + 1) * GROUP
        } else {
            self.keys
        }
    }
}

/// One matrix of the batch.
#[derive(Clone, Copy)]
pub(super) struct Batch {
    pub(super) query: Matrix,
    pub(super) key: Matrix,
    pub(super) value: Matrix,
    pub(super) mask: Option<MaskRows>,
    /// The matrix's `queries × values` output rows and `queries × 2` statistics.
    pub(super) published: Published,
}

impl Batch {
    /// Whether a key's values must be copied before a product can read them as a row.
    #[inline]
    pub(super) const fn gathers_values(&self) -> bool {
        self.value.column != ELEMENT
    }
}

/// One worker's scratch, carved from one span. Every region is written by the group that
/// reads it, so the span needs no initialization.
pub(super) struct Scratch {
    /// `GROUP × depth` packed queries.
    queries: *mut f32,
    /// `BLOCK × GROUP` scores, then probabilities, of one leaf.
    scores: *mut f32,
    /// `LANES × GROUP` canonical lane sums of a key-major tile.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    lanes: *mut f32,
    /// `GROUP × values` value sums of one leaf.
    current: *mut f32,
    /// `levels × GROUP × values` stacked value sums.
    levels: *mut f32,
    /// `levels` stacked statistics.
    statistics: *mut LeafStatistics,
    /// `keys × values` row-major values, when a batch gathers them.
    gathered: *mut f32,
    /// The value matrix `gathered` holds.
    gathered_from: *const u8,
}

impl Scratch {
    /// F32 elements one worker needs.
    pub(super) const fn elements(call: &Call, gathers: bool) -> usize {
        let fixed = GROUP * call.depth + BLOCK * GROUP + LANES * GROUP + GROUP * call.values;
        let stacked = call.levels() * (GROUP * call.values + size_of::<LeafStatistics>() / 4);
        fixed + stacked + if gathers { call.keys * call.values } else { 0 }
    }

    /// # Safety
    /// `span` holds [`Scratch::elements`] exclusive elements for the same call and gather.
    pub(super) const unsafe fn carve(span: *mut f32, call: &Call) -> Self {
        // SAFETY: every region is inside the span the caller sized with `elements`.
        unsafe {
            let queries = span;
            let scores = queries.add(GROUP * call.depth);
            let lanes = scores.add(BLOCK * GROUP);
            let current = lanes.add(LANES * GROUP);
            let levels = current.add(GROUP * call.values);
            let statistics = levels.add(call.levels() * GROUP * call.values);
            let gathered = statistics.add(call.levels() * (size_of::<LeafStatistics>() / 4));

            Self {
                queries,
                scores,
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                lanes,
                current,
                levels,
                statistics: statistics.cast(),
                gathered,
                gathered_from: std::ptr::null(),
            }
        }
    }
}

/// One group of one batch matrix.
struct Group<'call> {
    call: &'call Call,
    batch: &'call Batch,
    scratch: &'call Scratch,
    first_row: usize,
    rows: usize,
    layout: Layout,
    lanes: usize,
}

/// A key leaf: its first key and its key count.
type Leaf = (usize, usize);

/// Runs one group: packs its queries, walks its key leaves and publishes its rows.
///
/// # Safety
/// The host supports the call's ISA. The batch's operands are initialized over the call's
/// extents, its published spans are exclusive to this group's rows, and `scratch` was carved
/// for this call (with the gather when the batch needs it) and belongs to this worker.
pub(super) unsafe fn group(call: &Call, batch: &Batch, job: (usize, &mut Scratch)) {
    let (index, scratch) = job;
    let first_row = index * GROUP;
    let rows = (call.queries - first_row).min(GROUP);
    let horizon = call.horizon(index);

    let layout = if batch.key.row == ELEMENT {
        Layout::Queries
    } else if call.crosses(rows) && batch.key.column == ELEMENT {
        Layout::Crossed
    } else {
        Layout::Keys
    };

    // SAFETY: the caller proved the operands, the published rows and the scratch.
    unsafe {
        if batch.gathers_values()
            && scratch.gathered_from != batch.value.pointer.add(batch.value.base)
        {
            let values = Rows {
                matrix: batch.value,
                first_row: 0,
                rows: call.keys,
                columns: call.values,
            };
            gathered_rows(&values, scratch.gathered);
            scratch.gathered_from = batch.value.pointer.add(batch.value.base);
        }

        let group = Group {
            call,
            batch,
            scratch,
            first_row,
            rows,
            layout,
            lanes: call.lanes(rows),
        };
        group.pack();

        let block = Block {
            outputs: scratch.current,
            rows,
            values: call.values,
            isa: call.isa,
        };
        let mut levels = Levels::new(scratch.levels, scratch.statistics);
        let mut statistics = LeafStatistics {
            maxima: [f32::NEG_INFINITY; GROUP],
            sums: [0.0; GROUP],
        };

        for first in (0..horizon).step_by(BLOCK) {
            let leaf = (first, (horizon - first).min(BLOCK));
            let tile = group.scores(leaf);
            group.softmax((&tile, leaf.0), &mut statistics);
            group.values(&tile, leaf);

            if horizon > BLOCK {
                levels.push(&block, &mut statistics);
            }
        }

        if horizon > BLOCK {
            levels.fold(&block, &mut statistics);
        }

        let published = Published {
            outputs: batch.published.outputs.add(first_row * call.values),
            statistics: batch.published.statistics.add(first_row * 2),
        };
        let mut unordered = publish(&block, &statistics, published);

        // A NaN came from the row's own data or from a value no pair of the row reads.
        while unordered != 0 {
            let row = unordered.trailing_zeros() as usize;
            exact::row(call, batch, (first_row + row, scratch));
            unordered &= unordered - 1;
        }
    }
}

impl Group<'_> {
    /// Packs the group's scaled queries in the layout its score product reads.
    ///
    /// # Safety
    /// As for [`group`].
    unsafe fn pack(&self) {
        let queries = Rows {
            matrix: self.batch.query,
            first_row: self.first_row,
            rows: self.rows,
            columns: self.call.depth,
        };
        let pack = (self.call.scale, self.scratch.queries);

        // SAFETY: the group's query rows are initialized and the pack holds them, padded
        // lanes included.
        unsafe {
            if self.layout == Layout::Keys {
                scaled_transposed(self.call.isa, &queries, (pack.0, pack.1, self.lanes));
            } else {
                scaled_rows(self.call.isa, &queries, pack);
            }
        }
    }

    /// Writes one leaf's scores and returns their tile.
    ///
    /// # Safety
    /// As for [`group`]; the queries are packed and the leaf is inside the keys.
    unsafe fn scores(&self, leaf: Leaf) -> Tile {
        let (first, count) = leaf;
        let key = self.batch.key;

        // SAFETY: the leaf's keys are initialized, the pack holds the group's queries in the
        // form this layout reads, and the tile is inside the score scratch.
        unsafe {
            let contraction = Contraction {
                layout: self.layout,
                rows: self.rows,
                lanes: self.lanes,
                terms: self.call.depth,
                packed: self.scratch.queries,
                live: key
                    .pointer
                    .add(key.base)
                    .byte_offset(first as isize * key.row)
                    .cast(),
                live_row: key.row,
                live_term: key.column,
                count,
                span: count,
                out: self.scratch.scores,
            };
            tiles::tile(self.call, &contraction)
        }
    }

    /// Applies the masks and turns a tile into probabilities and leaf statistics. `scored`
    /// is the tile and its first key.
    ///
    /// # Safety
    /// As for [`group`]; the tile holds its leaf's scores.
    unsafe fn softmax(&self, scored: (&Tile, usize), statistics: &mut LeafStatistics) {
        let tile = scored.0;
        let placed = (tile, (self.first_row, scored.1));

        // SAFETY: the tile is initialized and exclusive, the mask covers its queries and
        // keys, and the lane scratch belongs to this worker.
        unsafe {
            if let Some(mask) = &self.batch.mask {
                apply_mask(self.call.isa, mask, placed);
            }
            if self.call.causal {
                apply_causal(placed);
            }

            match self.call.isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2 | Isa::Avx512) if tile.query_major() => {
                    softmax_avx2::query_major(tile, statistics);
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2 | Isa::Avx512) => {
                    softmax_avx2::key_major(tile, self.scratch.lanes, statistics);
                }
                _ => softmax::rows(tile, statistics),
            }
        }
    }

    /// The leaf's value sums `current[row][value]`, one ascending-key chain each.
    ///
    /// # Safety
    /// As for [`group`]; the tile holds the leaf's probabilities.
    unsafe fn values(&self, tile: &Tile, leaf: Leaf) {
        let (first, count) = leaf;
        let (call, value) = (self.call, self.batch.value);

        // SAFETY: the leaf's values are initialized (gathered when not adjacent) and the
        // value sums are inside this worker's scratch.
        unsafe {
            let (right, right_term) = if self.batch.gathers_values() {
                (
                    self.scratch.gathered.add(first * call.values).cast_const(),
                    call.values as isize * ELEMENT,
                )
            } else {
                let rows = value
                    .pointer
                    .add(value.base)
                    .byte_offset(first as isize * value.row);
                (rows.cast::<f32>(), value.row)
            };

            chain::product(
                call.isa,
                &ChainProduct {
                    rows: self.rows,
                    columns: call.values,
                    terms: count,
                    left: tile.scores,
                    left_row: tile.row_stride,
                    left_term: tile.key_stride,
                    right,
                    right_term,
                    out: self.scratch.current,
                    out_row: call.values as isize * ELEMENT,
                    resume: false,
                    publish: false,
                    blocking: call.blocking,
                },
            );
        }
    }
}
