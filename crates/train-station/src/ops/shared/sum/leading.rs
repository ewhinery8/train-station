//! Canonical sums over the leading extent of a contiguous `[extent, inner]` slab, for any
//! `inner` and any `extent`: the outputs sit next to each other in the input at every reduced
//! step, so every load and add is a vector across outputs.
//!
//! Each output is the tree over `x[step * stride + output]`: per block of `B` steps, lane `l`
//! takes steps `l, l + W, ...` in ascending order, lanes fold by halves, blocks combine
//! through the binary counter. Here:
//!
//! - up to `2 W` steps are read where they lie. The lane sum `x[l] + x[l + W]` is the first
//!   halving of `2 W` rows, so the whole block is one fold by halves;
//! - up to `4 W` steps are summed two lanes a pass: lanes `l` and `l + W / 2`, whose sum is
//!   the first halving of the lanes, into `W / 2` rows of `held`;
//! - beyond that, every lane is summed into its row of `held`, eight steps per pass. When
//!   the strip is the whole step (`cols == stride`) adjoining lanes are one contiguous run,
//!   so a pass is one loop over up to `W * cols` elements whatever `cols` is (1, 3, 7, ...);
//! - the fold by halves takes eight rows at a time, in registers, with one stored row per
//!   eight;
//! - no loop reads more than eight source runs at once, so the runs fit one set of an
//!   eight-way first-level cache when the step is a multiple of its way size;
//! - as in [`sum_rows`](crate::ops::shared::sum::rows), lanes are added raw and the result is
//!   settled by one `+ 0.0`.

use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::fold::{FoldLanes, TreeElement};
use crate::ops::shared::sum::leading_fold::{
    Counter, FAN, Rows, finish_row, fold_lanes, push_row, settle_row,
};
use crate::ops::shared::sum::leading_passes::lane_sums;

/// Widest register, in elements, that pads a scratch row.
const PAD: usize = 16;
/// Scratch rows of the fold: sixteen subtrees of `2 * 64` rows, then two.
const PARTS: usize = 2 * FAN + 2;

/// `extent` reduced steps of `cols` adjacent outputs; step starts are `stride` elements apart.
#[derive(Clone, Copy)]
pub(crate) struct Slab<E> {
    pub source: *const E,
    pub extent: usize,
    pub stride: usize,
    pub cols: usize,
}

/// Where a row of results goes: `room >= cols` elements may be written from `to`, and
/// `settle` adds the `+ 0.0` that makes the row a finished sum. An unsettled row is a node of
/// the tree for [`combine_runs`].
#[derive(Clone, Copy)]
pub(crate) struct Dest<E> {
    pub to: *mut E,
    pub room: usize,
    pub settle: bool,
}

/// The unsettled sums of `count` consecutive runs of one slab of `cols` outputs: row `i`
/// starts `i * step` elements from `rows`.
#[derive(Clone, Copy)]
pub(crate) struct Runs<E> {
    pub rows: *const E,
    pub step: usize,
    pub count: usize,
    pub cols: usize,
}

/// Bytes of scratch one strip may use: half of a 256 KiB second-level cache, the smallest
/// beside AVX2. Every scratch row stands for at least five source rows, so the scratch is a
/// fraction of the traffic, and a wider strip makes every source run longer.
const SCRATCH_BYTES: usize = 128 << 10;

/// Outputs per strip by the scratch rows a strip needs.
#[derive(Clone, Copy)]
pub(crate) struct Strips {
    /// Lanes summed into rows of `held` (`extent > 2 W`).
    pub far: usize,
    /// Steps read where they lie (`extent <= 2 W`): the scratch is eight rows of `parts`.
    pub wide: usize,
}

impl Strips {
    /// The widths the byte budget gives for `E`.
    pub(crate) const fn new<E: TreeElement>() -> Self {
        Self {
            far: SCRATCH_BYTES / (E::LANES * size_of::<E>()),
            wide: SCRATCH_BYTES / (FAN * size_of::<E>()),
        }
    }

    /// Outputs one strip takes of a slab of `extent` steps and `cols` outputs. At most eight
    /// steps fold in registers with no scratch row, so one strip takes every output.
    #[inline(always)]
    const fn width<E: TreeElement>(self, extent: usize, cols: usize) -> usize {
        let widest = if extent <= FAN {
            cols
        } else if extent <= FAN * FAN {
            self.wide
        } else if extent <= 2 * E::LANES {
            // Sixteen scratch rows rather than eight.
            self.wide.div_ceil(2)
        } else {
            self.far
        };

        if widest < cols { widest } else { cols }
    }
}

/// Elements of a scratch row of `cols` outputs: the outputs plus the padding one register may
/// write past them.
#[inline(always)]
pub(crate) const fn padded(cols: usize) -> usize {
    cols.next_multiple_of(PAD) + PAD
}

/// Counter slots a tree over `blocks` blocks (or runs) occupies.
#[inline(always)]
const fn slots(blocks: usize) -> usize {
    (usize::BITS - blocks.leading_zeros()) as usize + 1
}

/// One worker's scratch rows, carved from memory its owner checked out.
pub(crate) struct LeadingScratch<E> {
    /// Lane sums of one block of one strip, lane-major.
    held: *mut E,
    /// One row per subtree of eight rows, level after level.
    parts: *mut E,
    /// The block sums on their way into the counter.
    sums: *mut E,
    /// Counter slots, one row each.
    stack: *mut E,
    /// Elements between counter rows for the strip width in use.
    row: usize,
}

impl<E: TreeElement> LeadingScratch<E> {
    /// Elements [`Self::carve`] takes for slabs of `extent` steps and `cols` outputs. Zero
    /// when the steps fold in registers.
    pub(crate) const fn elements(extent: usize, cols: usize) -> usize {
        if extent <= FAN {
            return 0;
        }

        let row = padded(Strips::new::<E>().width::<E>(extent, cols));
        let held = if extent > 2 * E::LANES { E::LANES } else { 0 };

        (held + PARTS + 1 + slots(extent.div_ceil(E::BLOCK))) * row
    }

    /// The scratch of one worker at `store`.
    ///
    /// # Safety
    /// `store` addresses [`Self::elements`]`(extent, cols)` exclusive elements. Every slab
    /// reduced with the result has at most `cols` outputs, and either `extent` steps or at
    /// most `extent` steps and no more outputs than the narrowest strip.
    pub(crate) const unsafe fn carve(store: *mut E, extent: usize, cols: usize) -> Self {
        let row = padded(Strips::new::<E>().width::<E>(extent, cols));
        let held = if extent > 2 * E::LANES { E::LANES } else { 0 };
        let parts = store.wrapping_add(held * row);
        let sums = parts.wrapping_add(PARTS * row);

        Self {
            held: store,
            parts,
            sums,
            stack: sums.wrapping_add(row),
            row,
        }
    }
}

/// Writes the canonical sum over the slab's extent of each of its `cols` outputs.
///
/// # Safety
/// The caller's target features include `L`'s. The slab is `extent` steps of `cols`
/// initialized elements and `dest.to` is `dest.room >= cols` exclusive elements, of which the
/// first `cols` receive the sums (later ones may be overwritten with unspecified values).
/// `scratch` was carved for this slab. `R * L::WIDTH` is the tree's lane count.
#[inline(always)]
pub(crate) unsafe fn reduce_leading<L: FoldLanes, const R: usize>(
    slab: &Slab<L::Elem>,
    dest: Dest<L::Elem>,
    scratch: &mut LeadingScratch<L::Elem>,
) where
    L::Elem: TreeElement,
{
    const { assert!(R * L::WIDTH == <L::Elem as TreeElement>::LANES) };

    let widest = Strips::new::<L::Elem>().width::<L::Elem>(slab.extent, slab.cols);
    scratch.row = padded(widest);
    let mut first = 0;

    while first < slab.cols {
        let cols = widest.min(slab.cols - first);
        let part = Slab {
            // SAFETY: column `first` is inside every step.
            source: unsafe { slab.source.add(first) },
            cols,
            ..*slab
        };
        let to = Dest {
            // SAFETY: output `first` is inside the destination.
            to: unsafe { dest.to.add(first) },
            room: dest.room - first,
            settle: dest.settle,
        };
        // SAFETY: the strip is inside the slab and the destination.
        unsafe { strip::<L>(&part, to, scratch) };
        first += cols;
    }
}

/// Writes a slab's sums from the unsettled sums of its runs, the unit a team splits a long
/// extent into when the slab has too few outputs to split.
///
/// Run `i` covers the slab's steps from block `i * chunk` for one power of two `chunk` of
/// blocks; only the last run may be shorter. Such a run is a node of the block tree, and the
/// counter over runs splits where the counter over blocks does, so the sums have the bits
/// of [`reduce_leading`] over the whole slab.
///
/// # Safety
/// The caller's target features include `L`'s. `runs` holds at least one row as its type
/// says, `dest` is as for [`reduce_leading`], and `scratch` was carved for the slab.
#[inline(always)]
pub(crate) unsafe fn combine_runs<L: FoldLanes>(
    runs: &Runs<L::Elem>,
    dest: Dest<L::Elem>,
    scratch: &mut LeadingScratch<L::Elem>,
) where
    L::Elem: TreeElement,
{
    let strip = Strips::new::<L::Elem>().far.min(runs.cols);
    let sums = scratch.sums;
    let mut first = 0;

    while first < runs.cols {
        let cols = strip.min(runs.cols - first);
        let counter = Counter {
            slots: scratch.stack,
            row: padded(strip),
            cols,
        };
        let mut occupied = 0u64;
        // SAFETY: run rows hold `runs.cols` initialized elements; `sums` and the counter
        // slots are padded scratch rows of the strip.
        unsafe {
            for i in 0..runs.count {
                let run = runs.rows.add(i * runs.step + first);
                let mut k = 0;
                while k + L::WIDTH <= cols {
                    L::load(run.add(k)).store(sums.add(k));
                    k += L::WIDTH;
                }
                if k < cols {
                    // The counter moves whole registers: the lanes past the row are zeros.
                    let mask = <L::Mask as LaneMask>::first_n(cols - k);
                    L::load_masked(run.add(k), mask).store(sums.add(k));
                }
                push_row::<L>(&counter, &mut occupied, sums);
            }

            finish_row::<L>(&counter, occupied, sums);
            let to = Dest {
                to: dest.to.add(first),
                room: dest.room - first,
                settle: dest.settle,
            };
            settle_row::<L>(sums, cols, to);
        }
        first += cols;
    }
}

/// One strip of outputs over every block of steps.
///
/// # Safety
/// As for [`reduce_leading`]; `part.cols` is at most the strip width `scratch.row` pads.
#[inline(always)]
unsafe fn strip<L: FoldLanes>(
    part: &Slab<L::Elem>,
    dest: Dest<L::Elem>,
    scratch: &mut LeadingScratch<L::Elem>,
) where
    L::Elem: TreeElement,
{
    let size = <L::Elem as TreeElement>::BLOCK;
    let blocks = part.extent.div_ceil(size);

    if blocks <= 1 {
        // SAFETY: one block of `extent` steps.
        unsafe { block::<L>(part, dest, scratch) };
        return;
    }

    let sums = scratch.sums;
    let counter = Counter {
        slots: scratch.stack,
        row: scratch.row,
        cols: part.cols,
    };
    let carry = Dest {
        to: sums,
        room: scratch.row,
        settle: false,
    };
    let mut occupied = 0u64;

    // The counter moves whole registers: the lanes of the last one past the strip start
    // as zeros, and no block writes them.
    if !part.cols.is_multiple_of(L::WIDTH) {
        let zero = L::splat(<L::Elem as CanonicalFloat>::ZERO);
        // SAFETY: `sums` is a scratch row padded a register past the strip.
        unsafe { zero.store(sums.add(part.cols - part.cols % L::WIDTH)) };
    }

    for j in 0..blocks {
        let own = Slab {
            // SAFETY: block `j` starts inside the slab.
            source: unsafe { part.source.add(j * size * part.stride) },
            extent: size.min(part.extent - j * size),
            ..*part
        };
        // SAFETY: the block is inside the slab; `sums` and the slots are scratch rows.
        unsafe {
            block::<L>(&own, carry, scratch);
            push_row::<L>(&counter, &mut occupied, sums);
        }
    }

    // SAFETY: at least one slot is occupied; `sums` is a padded scratch row.
    unsafe {
        finish_row::<L>(&counter, occupied, sums);
        settle_row::<L>(sums, part.cols, dest);
    }
}

/// The unsettled tree of one block of one strip: `part.extent` steps, at most a block.
///
/// # Safety
/// As for [`strip`].
#[inline(always)]
unsafe fn block<L: FoldLanes>(
    part: &Slab<L::Elem>,
    dest: Dest<L::Elem>,
    scratch: &mut LeadingScratch<L::Elem>,
) where
    L::Elem: TreeElement,
{
    let width = <L::Elem as TreeElement>::LANES;
    let steps = part.extent;

    // Up to two steps per lane fold where they lie: step `l + W` is row `l + W` of a fold
    // of `2 W` rows, whose first halving is the lane sum `x[l] + x[l + W]`.
    if steps <= 2 * width {
        let rows = Rows {
            base: part.source,
            step: part.stride,
            cols: part.cols,
        };
        // SAFETY: `steps` rows of `cols` initialized elements.
        unsafe { fold_tree::<L>((rows, steps), dest, scratch.parts) };
        return;
    }

    // Up to four steps per lane: lanes `l` and `l + W / 2` are summed in one pass and added,
    // the first halving of the lanes, so `held` is `W / 2` rows and no pass reads more than
    // eight runs.
    let paired = steps <= 4 * width;
    let rows = Rows {
        base: scratch.held.cast_const(),
        step: part.cols,
        cols: part.cols,
    };
    let count = if paired { width / 2 } else { width };
    // SAFETY: `held` is `W` rows of the strip plus a register of padding, which the lane
    // sums fill before the fold reads them.
    unsafe {
        lane_sums::<L>(part, paired, scratch.held);
        fold_tree::<L>((rows, count), dest, scratch.parts);
    }
}

/// The fold by halves of `from.1` rows into `dest`, eight rows at a time through `parts`.
///
/// Subtree `r` of a level folds rows `r, r + fan, ...` into scratch row `r`; the subtrees
/// then fold the same way. When the rows adjoin (`step == cols`), subtrees `r..r + n` with
/// the same row count are one fold over `n * cols` adjacent elements: the first `ragged`
/// subtrees have one row more than the others.
///
/// # Safety
/// The caller's target features include `L`'s. The rows are present and hold `cols`
/// initialized elements each, `dest` is as for [`reduce_leading`], and `parts` is
/// [`PARTS`] padded rows of the strip.
#[inline(always)]
unsafe fn fold_tree<L: FoldLanes>(
    from: (Rows<L::Elem>, usize),
    dest: Dest<L::Elem>,
    parts: *mut L::Elem,
) where
    L::Elem: TreeElement,
{
    let (mut rows, mut count) = from;
    let cols = rows.cols;
    let mut area = parts;
    let mut room = PARTS * padded(cols);

    while count > FAN {
        let fan = count.next_power_of_two() / FAN;
        let (full, ragged) = (count / fan, count % fan);
        let adjoin = rows.step == cols;
        let jobs = match (adjoin, ragged) {
            (true, 0) => 1,
            (true, _) => 2,
            (false, _) => fan,
        };

        for j in 0..jobs {
            let (first, subtrees, present) = if !adjoin {
                (j, 1, full + usize::from(j < ragged))
            } else if ragged == 0 {
                (0, fan, full)
            } else if j == 0 {
                (0, ragged, full + 1)
            } else {
                (ragged, fan - ragged, full)
            };
            let to = Dest {
                to: area.wrapping_add(first * cols),
                room: room - first * cols,
                settle: false,
            };
            let picked = Rows {
                cols: subtrees * cols,
                ..rows
            };
            // SAFETY: the picked rows are present and hold `cols` initialized elements
            // each; scratch rows are written in ascending order, so a last register that
            // runs past a row lands in a row written later or in the padding.
            unsafe { fold_lanes::<L>(&picked, (first, fan, present), to) };
        }

        rows = Rows {
            base: area.cast_const(),
            step: cols,
            cols,
        };
        count = fan;
        area = area.wrapping_add(fan * cols);
        room -= fan * cols;
    }

    // SAFETY: `count` present rows of `cols` initialized elements.
    unsafe { fold_lanes::<L>(&rows, (0, 1, count), dest) };
}
