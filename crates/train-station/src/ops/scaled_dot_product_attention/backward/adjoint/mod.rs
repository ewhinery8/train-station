//! The fused vector-Jacobian product of one group of query rows.
//!
//! A job recomputes one key leaf's scores and probabilities from the saved row statistics,
//! forms the output-gradient products `dp` beside them, and turns those into the score
//! adjoints `W`. A job that forms rows walks every key of its group: it sums the rows'
//! deltas and continues each query gradient row across the leaves. A job that fills columns
//! adds its group's terms to the key and value gradients of its keys, which continue across
//! the groups in ascending order: the first group to reach a key starts its chains, and the
//! last group publishes them. One worker does both in one walk; several split the columns
//! by key range after the rows are formed. Every gradient element is one ascending chain
//! either way.
//!
//! Batch matrices that read one operand matrix continue its gradient chains in ascending
//! batch order: the first starts them and the last publishes them.
//!
//! An excluded pair has the score `-inf`, so its probability is `+0.0` and it enters every
//! product as a zero factor: beside finite operands it leaves each sum and chain as it was,
//! and beside an operand that is not finite it makes a NaN that nothing later absorbs. A
//! job therefore reports a NaN in any delta it forms or gradient it publishes, and the
//! driver computes the gradients of that job's batch matrices again one pair at a time,
//! without the excluded pairs.

mod rows;

use super::adjoint_scratch::Scratch;
use super::{adjoint_passes, adjoint_passes::Counter, adjoint_passes::Facts, adjoint_passes::Pair};
use crate::ops::scaled_dot_product_attention::forward::{Call, GROUP};
use crate::ops::scaled_dot_product_attention::kernels::pack::{
    Rows, gathered_rows, scaled_rows, scaled_transposed,
};
use crate::ops::scaled_dot_product_attention::masks::{MaskRows, apply_causal, apply_mask};
use crate::ops::scaled_dot_product_attention::shape::Matrix;
use crate::ops::scaled_dot_product_attention::softmax::Tile;
use crate::ops::scaled_dot_product_attention::{tiles, tiles::Contraction, tiles::Layout};
use crate::ops::shared::canonical::BLOCK;

const ELEMENT: isize = size_of::<f32>() as isize;

/// The gradient rows of one operand matrix, as one batch matrix continues them.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Target {
    /// The operand matrix's row-major gradient rows.
    pub(in crate::ops::scaled_dot_product_attention) rows: *mut f32,
    /// Whether an earlier batch matrix already started the rows' chains.
    pub(in crate::ops::scaled_dot_product_attention) resumed: bool,
    /// Whether this batch matrix is the last to continue them, so its jobs publish them.
    pub(in crate::ops::scaled_dot_product_attention) last: bool,
}

/// What the score adjoints of one batch matrix need beside its scores.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Weighed {
    pub(in crate::ops::scaled_dot_product_attention) value: Matrix,
    /// `queries` row deltas: written by the jobs that form rows, read by every later job.
    pub(in crate::ops::scaled_dot_product_attention) deltas: *mut f32,
}

/// One matrix of the batch.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Batch {
    pub(in crate::ops::scaled_dot_product_attention) query: Matrix,
    pub(in crate::ops::scaled_dot_product_attention) key: Matrix,
    pub(in crate::ops::scaled_dot_product_attention) mask: Option<MaskRows>,
    /// The output's gradient, `queries × values`.
    pub(in crate::ops::scaled_dot_product_attention) seed: Matrix,
    /// The forward's saved `queries × 2` statistics.
    pub(in crate::ops::scaled_dot_product_attention) statistics: *const f32,
    /// Present when a gradient reads the score adjoints.
    pub(in crate::ops::scaled_dot_product_attention) weighed: Option<Weighed>,
    /// Row-major gradients: `queries × depth`, `keys × depth` and `keys × values`.
    pub(in crate::ops::scaled_dot_product_attention) query_gradient: Option<Target>,
    pub(in crate::ops::scaled_dot_product_attention) key_gradient: Option<Target>,
    pub(in crate::ops::scaled_dot_product_attention) value_gradient: Option<Target>,
}

/// What one job covers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::ops::scaled_dot_product_attention) struct Span {
    pub(in crate::ops::scaled_dot_product_attention) group: usize,
    /// The keys it covers, `first..end`: every key when it forms rows.
    pub(in crate::ops::scaled_dot_product_attention) keys: (usize, usize),
    /// Forms the group's row deltas and its query gradient rows.
    pub(in crate::ops::scaled_dot_product_attention) rows: bool,
    /// Adds the group's terms to the key and value gradients of its keys.
    pub(in crate::ops::scaled_dot_product_attention) columns: bool,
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

/// A run of keys inside one leaf: its first key and its key count.
type Leaf = (usize, usize);

/// The gradients one job continues: the query rows, then the key and value rows.
type Targets = (Option<Target>, [Option<Target>; 2]);

/// Runs one job. Returns whether a delta it formed or a gradient it published is a NaN.
///
/// # Safety
/// The host supports the call's ISA. The batch's operands, seed and statistics are
/// initialized over the call's extents. A job that forms rows owns its group's deltas and
/// query gradient rows; otherwise the group's deltas are already written. A job that fills
/// columns owns the key and value gradient rows of its keys, which every earlier group and
/// every earlier batch matrix of the rows' class have already continued in ascending order.
/// `scratch` was carved for this call (with the gather when the batch needs it) and belongs
/// to this worker.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn group(
    call: &Call,
    batch: &Batch,
    job: (Span, &mut Scratch),
) -> bool {
    let (span, scratch) = job;
    let first_row = span.group * GROUP;
    let rows = (call.queries - first_row).min(GROUP);
    let reach = call.horizon(span.group);
    let (first, end) = (span.keys.0, span.keys.1.min(reach));

    let targets: Targets = (
        batch.query_gradient.filter(|_| span.rows),
        [
            batch.key_gradient.filter(|_| span.columns),
            batch.value_gradient.filter(|_| span.columns),
        ],
    );

    if span.group + 1 == call.groups() && reach < span.keys.1 {
        // No group reaches these keys: their gradients are the empty chain.
        let unreached = (first.max(reach), span.keys.1);
        for (target, width) in targets.1.into_iter().zip([call.depth, call.values]) {
            if let Some(target) = target.filter(|target| !target.resumed) {
                // SAFETY: the caller proved the gradient rows of the job's keys.
                unsafe {
                    let rows = target.rows.add(unreached.0 * width);
                    std::ptr::write_bytes(rows, 0, (unreached.1 - unreached.0) * width);
                }
            }
        }
    }

    let forms = span.rows && batch.weighed.is_some();
    let weighs = targets.0.is_some() || targets.1[0].is_some();
    if first >= end || !(forms || weighs || targets.1[1].is_some()) {
        return false;
    }

    let value = batch.weighed.map(|weighed| weighed.value);
    let near = |matrix: &Matrix| matrix.row == ELEMENT;
    let adjacent = |matrix: &Matrix| matrix.column == ELEMENT;
    let layout = if near(&batch.key) && value.as_ref().is_none_or(near) {
        Layout::Queries
    } else if call.crosses(rows) && adjacent(&batch.key) && value.as_ref().is_none_or(adjacent) {
        Layout::Crossed
    } else {
        Layout::Keys
    };

    // SAFETY: the caller proved the operands, the gradients and the scratch.
    unsafe {
        let from = batch.key.pointer.add(batch.key.base);
        if targets.0.is_some() && batch.key.column != ELEMENT && scratch.gathered_from != from {
            let keys = Rows {
                matrix: batch.key,
                first_row: 0,
                rows: call.keys,
                columns: call.depth,
            };
            gathered_rows(&keys, scratch.gathered);
            scratch.gathered_from = from;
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

        let mut facts = group.facts(weighs && !forms);
        let kept = if forms {
            group.deltas(&mut facts, end)
        } else {
            None
        };
        let mut unordered = forms && facts.deltas[..rows].iter().any(|delta| delta.is_nan());
        if !weighs && targets.1[1].is_none() {
            return unordered;
        }

        for (index, start) in (first..end).step_by(BLOCK).enumerate() {
            let leaf = (start, (end - start).min(BLOCK));
            let probabilities = match kept {
                Some(pair) => pair.probabilities,
                None => group.probabilities(leaf, &facts),
            };
            let pair = Pair {
                probabilities,
                adjoints: match kept {
                    Some(pair) => pair.adjoints,
                    None if weighs => group.products(leaf),
                    // Without score adjoints only the probabilities are read.
                    None => probabilities,
                },
            };
            if weighs {
                adjoint_passes::weights(call.isa, &pair, &facts);
            }

            if let Some(target) = targets.0 {
                let resume = index != 0 || target.resumed;
                group.query_rows(&pair.adjoints, (leaf, resume, target.rows));
            }
            unordered |= group.key_rows(&pair, ((leaf, span.group), targets.1));
        }

        if let Some(target) = targets.0.filter(|target| target.last) {
            let finished = (target.rows.add(first_row * call.depth), rows * call.depth);
            unordered |= adjoint_passes::published(call.isa, finished, Some(call.scale));
        }

        unordered
    }
}

impl Group<'_> {
    /// Packs the group's scaled queries and output gradients, by row and (for key-major
    /// tiles) transposed.
    ///
    /// # Safety
    /// As for [`group`].
    unsafe fn pack(&self) {
        let (call, scratch) = (self.call, self.scratch);
        let rows = |matrix: Matrix, columns: usize| Rows {
            matrix,
            first_row: self.first_row,
            rows: self.rows,
            columns,
        };
        let packs = [
            (
                rows(self.batch.query, call.depth),
                call.scale,
                scratch.queries,
            ),
            (rows(self.batch.seed, call.values), 1.0, scratch.seeds),
        ];

        for (source, scale, pack) in packs {
            // SAFETY: the group's rows are initialized and each pack holds both forms.
            unsafe {
                scaled_rows(call.isa, &source, (scale, pack));
                if self.layout == Layout::Keys {
                    let across = pack.add(GROUP * source.columns);
                    scaled_transposed(call.isa, &source, (scale, across, self.lanes));
                }
            }
        }
    }

    /// The rows' saved statistics, with their deltas when an earlier job formed them.
    ///
    /// # Safety
    /// As for [`group`]; the deltas are written when `formed`.
    unsafe fn facts(&self, formed: bool) -> Facts {
        let mut facts = Facts {
            maxima: [0.0; GROUP],
            sums: [1.0; GROUP],
            deltas: [0.0; GROUP],
        };

        for row in 0..self.rows {
            // SAFETY: the row's statistics and delta are inside the batch's spans.
            unsafe {
                let saved = self.batch.statistics.add(2 * (self.first_row + row));
                facts.maxima[row] = saved.read();
                facts.sums[row] = saved.add(1).read();
                if let Some(weighed) = self.batch.weighed.filter(|_| formed) {
                    facts.deltas[row] = weighed.deltas.add(self.first_row + row).read();
                }
            }
        }

        facts
    }

    /// Forms the rows' deltas over the keys below `end` and stores them. Returns the tiles
    /// when one leaf held every key, so the caller does not form them again.
    ///
    /// # Safety
    /// As for [`group`]; the packs are written and the batch is weighed.
    unsafe fn deltas(&self, facts: &mut Facts, end: usize) -> Option<Pair> {
        let mut counter = Counter::new();
        let mut kept = None;

        for start in (0..end).step_by(BLOCK) {
            let leaf = (start, (end - start).min(BLOCK));
            // SAFETY: the leaf is inside the keys, and the lane scratch is this worker's.
            unsafe {
                let pair = Pair {
                    probabilities: self.probabilities(leaf, facts),
                    adjoints: self.products(leaf),
                };
                counter.push(adjoint_passes::products(
                    self.call.isa,
                    &pair,
                    self.scratch.lanes,
                ));
                kept = Some(pair);
            }
        }

        let sums = counter.fold();
        let weighed = self.batch.weighed.expect("a job forms deltas when weighed");
        for (row, &sum) in sums.iter().enumerate().take(self.rows) {
            facts.deltas[row] = sum;
            // SAFETY: the row's delta belongs to this job.
            unsafe { weighed.deltas.add(self.first_row + row).write(sum) };
        }

        kept.filter(|_| end <= BLOCK)
    }

    /// One leaf tile of the group's rows against the leaf's rows of `live`.
    ///
    /// # Safety
    /// As for [`group`]; `sides` is `((packed, live), (terms, out))`: `packed` holds the
    /// group's rows of `terms` terms in both forms, and the leaf is inside `live`.
    unsafe fn tile(&self, leaf: Leaf, sides: ((*mut f32, Matrix), (usize, *mut f32))) -> Tile {
        let (first, count) = leaf;
        let ((packed, live), shape) = sides;
        let call = self.call;

        // SAFETY: the transposed pack follows the rows, the leaf's rows are inside the
        // live matrix, and the tile is inside this worker's scratch.
        unsafe {
            let contraction = Contraction {
                layout: self.layout,
                rows: self.rows,
                lanes: self.lanes,
                terms: shape.0,
                packed: if self.layout == Layout::Keys {
                    packed.add(GROUP * shape.0)
                } else {
                    packed
                },
                live: live
                    .pointer
                    .add(live.base)
                    .byte_offset(first as isize * live.row)
                    .cast(),
                live_row: live.row,
                live_term: live.column,
                count,
                span: if call.vector() {
                    count.next_multiple_of(8)
                } else {
                    count
                },
                out: shape.1,
            };
            tiles::tile(call, &contraction)
        }
    }

    /// One leaf's probabilities, from its scores and the rows' saved statistics.
    ///
    /// # Safety
    /// As for [`group`]; the packs are written and the leaf is inside the keys.
    unsafe fn probabilities(&self, leaf: Leaf, facts: &Facts) -> Tile {
        let (call, scratch) = (self.call, self.scratch);

        // SAFETY: the tile is inside this worker's scratch, and the mask covers the
        // group's queries and the leaf's keys.
        unsafe {
            let shape = (call.depth, scratch.scores);
            let probabilities = self.tile(leaf, ((scratch.queries, self.batch.key), shape));
            let placed = (&probabilities, (self.first_row, leaf.0));

            if let Some(mask) = &self.batch.mask {
                apply_mask(call.isa, mask, placed);
            }
            if call.causal {
                apply_causal(placed);
            }
            adjoint_passes::probabilities(call.isa, &probabilities, facts);
            probabilities
        }
    }

    /// One leaf's output-gradient products `dp`.
    ///
    /// # Safety
    /// As for [`group`]; the packs are written, the leaf is inside the keys and the batch
    /// is weighed.
    unsafe fn products(&self, leaf: Leaf) -> Tile {
        let (call, scratch) = (self.call, self.scratch);
        let weighed = self.batch.weighed.expect("score adjoints read the values");

        // SAFETY: the tile is inside this worker's scratch.
        unsafe {
            let shape = (call.values, scratch.adjoints);
            self.tile(leaf, ((scratch.seeds, weighed.value), shape))
        }
    }
}
