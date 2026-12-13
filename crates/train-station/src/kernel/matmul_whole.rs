//! Analytic blocking for the AVX2 whole-product matmul drivers.
//!
//! These drivers own the loops around the register tile, so each tile extent is sized for
//! what its loop keeps in which cache. Live operands sweep a few K terms at a time over an
//! output block held in L2. Packs copy the right operand into panels held in L1 one at a
//! time and reread from L2.
//!
//! Operands a tile can read in place stay live: measured on a 48 KiB 12-way L1, live sweeps
//! beat packs at every size, serial and in teams, including widths whose right rows collide
//! in L1. Packing is for operands a tile cannot read in place, and stays a tuning candidate
//! where rows collide, because how much a collision costs depends on the L1 ways.

use crate::kernel::configuration::{IsaLane, PackingChoice};
use crate::kernel::matmul_blocking::{
    CacheBudget, MatmulBlocking, PackGate, PartitionMode, microkernel_for_bytes, should_pack,
};

/// Bytes one way of an L1 data cache spans.
///
/// L1 is indexed by the page offset on the x86 cores these drivers run on (32 KiB 8-way,
/// 48 KiB 12-way), so a way is one page whatever the capacity.
const L1_WAY_BYTES: u64 = 4096;
const L1_DEFAULT: u64 = 32 * 1024;
const L2_DEFAULT: u64 = 256 * 1024;

/// Rows in a live output block: 42 six-row strips reuse the right rows of each sweep.
const LIVE_ROWS: u64 = 252;

/// K terms of a live sweep: right rows as far apart as half a way then fill at most
/// sixteen lines of an L1 set, which a 12-way cache holds only when they do not collide.
const SWEEP_TERMS: u16 = 32;

/// Bytes of one operand in a leaf block of a one-column product's sum tree.
pub(crate) const COLUMN_BLOCK_BYTES: u64 = 4096;

/// How a product's operands reach the register tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum TileFeed {
    /// The per-tile drivers, with their packing gate and blocking.
    PerTile,
    /// Whole-product drivers on operands a tile reads in place: the left operand's rows hold
    /// their K terms adjacently and the right operand's K rows hold their columns
    /// adjacently, `right_row_bytes` apart.
    InPlace { right_row_bytes: u64 },
    /// Whole-product drivers on operands a tile cannot read in place: the K terms of the
    /// left operand's rows are not adjacent (`left`), or the columns of the right operand's
    /// K rows are not (`right`). The drivers pack the right operand, and the left one when
    /// it is the strided one; a strided operand is the slow one to pack.
    Strided { left: bool, right: bool },
    /// Whole-product drivers on at most `ACROSS_ROWS` rows against a right operand whose
    /// columns are apart and each hold their K terms adjacently, as a projection's weight
    /// does. Squares of the right operand are transposed in registers, so it is read once
    /// where it lies and nothing is packed.
    Across,
}

/// Bytes of the vector the across products run on: AVX2.
const ACROSS_VECTOR_BYTES: usize = 32;

/// Rows a product of [`TileFeed::Across`] has at most for elements of `element_bytes`: one
/// and a half vectors of them, twelve of F32 and six of F64.
///
/// The bound is a count of fused multiply-adds, not a timing. For each right element an
/// across product spends `rows / lanes` of a vector multiply-add and a constant register
/// transpose, however the operand lies in the caches. The alternative packs the rows and
/// spends one whole vector multiply-add for every started vector of rows, so it does the
/// same work at a whole number of vectors and more in between, but runs its multiply-adds
/// from registers with nothing else to do. One vector of rows therefore always goes
/// across, two whole vectors never do, and the bound sits halfway.
///
/// Measured for that model on one worker of a Core Ultra 9 275HX, 512 terms into 1536
/// columns, across over the packed alternative: F32 at 5, 8, 9, 10, 12, 14 and 16 rows
/// 0.60, 0.73, 0.80, 0.89, 1.03, 1.14 and 1.39; F64 at 5, 6, 8, 10, 12 and 16 rows 0.69,
/// 0.77, 1.56, 0.97, 1.20 and 1.69. The F64 alternative is slow at 5 and 6 rows, a partial
/// second vector, and fast at 8, two whole ones.
pub(crate) const fn across_rows(element_bytes: usize) -> usize {
    let lanes = ACROSS_VECTOR_BYTES / if element_bytes == 0 { 1 } else { element_bytes };
    3 * lanes / 2
}

/// The most rows an across product of F32 or F64 has.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const ACROSS_ROWS: usize = across_rows(size_of::<f32>());

/// Matrix extents of one product.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct WholeShape {
    pub rows: usize,
    pub columns: usize,
    pub k: usize,
}

/// Whether live right rows `right_row_bytes` apart collide in L1.
///
/// A sweep reads [`SWEEP_TERMS`] right rows per tile. Rows a multiple of half a way apart
/// put all of them in two places of a set's index, more lines than the set has ways.
#[inline]
const fn rows_collide(right_row_bytes: u64) -> bool {
    right_row_bytes != 0 && right_row_bytes.is_multiple_of(L1_WAY_BYTES / 2)
}

/// Whether the live right rows of `feed` collide in L1, so a pack may win on some hardware.
pub(crate) fn feed_collides(feed: TileFeed) -> bool {
    matches!(feed, TileFeed::InPlace { right_row_bytes } if rows_collide(right_row_bytes))
}

/// Whether the whole-product drivers pack this product.
pub(crate) fn whole_packs(feed: TileFeed, shape: WholeShape, mr: u16) -> bool {
    match feed {
        TileFeed::PerTile | TileFeed::InPlace { .. } | TileFeed::Across => false,
        TileFeed::Strided { .. } => should_pack(PackGate {
            rows: shape.rows,
            columns: shape.columns,
            k: shape.k,
            mr,
        }),
    }
}

/// Whether the whole-product drivers pack a product of this feed, shape and element width.
pub(crate) fn feed_packs(feed: TileFeed, shape: WholeShape, element_bytes: u32) -> bool {
    let (mr, _) = microkernel_for_bytes(IsaLane::Avx2, element_bytes);
    whole_packs(feed, shape, mr)
}

/// Blocking for the AVX2 whole-product drivers with the given packing.
pub(crate) fn whole_blocking(
    feed: TileFeed,
    shape: WholeShape,
    plan: (CacheBudget, PackingChoice),
) -> MatmulBlocking {
    let (budget, packing) = plan;
    let (mr, nr) = microkernel_for_bytes(IsaLane::Avx2, budget.element_bytes);
    let (kc, mc, nc) = if packing == PackingChoice::SharedPanel {
        panel_tiles(shape, budget)
    } else {
        live_tiles(shape, budget, feed_collides(feed))
    };

    MatmulBlocking {
        mr,
        nr,
        kc,
        mc,
        nc,
        packing,
        partition: PartitionMode::Static,
    }
}

/// `(kc, mc, nc)` for live operands: K terms per sweep and the output block they sweep.
fn live_tiles(shape: WholeShape, budget: CacheBudget, collide: bool) -> (u16, u16, u16) {
    let bytes = u64::from(budget.element_bytes.max(1));
    let (mr, nr) = microkernel_for_bytes(IsaLane::Avx2, budget.element_bytes);
    let (strip, tile) = (2 * u64::from(mr), u64::from(nr));
    let l1 = budget.l1_bytes.unwrap_or(L1_DEFAULT);
    let l2 = budget.l2_bytes.unwrap_or(L2_DEFAULT);

    // An output block stays in half of L2 while its sweeps reload and store it.
    let block = (l2 / 2) / bytes;
    let widest = ((block / LIVE_ROWS) / tile).max(1) * tile;
    let nc = (shape.columns as u64)
        .next_multiple_of(tile)
        .clamp(tile, widest);
    let mc = ((block / nc) / strip * strip).clamp(4 * strip, 4092);

    let kc = if shape.columns <= 1 {
        // One output column is the canonical tree over its K terms: a leaf block of the
        // tree, whatever the caches.
        (COLUMN_BLOCK_BYTES / bytes).max(1) as u16
    } else if shape.rows <= 2 * usize::from(mr) {
        // One or two strips reuse nothing, so the sweep only has to keep its right rows
        // within the streams the prefetchers follow and the ways of an L1 set.
        if collide { 8 } else { 16 }
    } else if 2 * u64::from(SWEEP_TERMS) * nc * bytes <= l1 * 2 / 3 {
        // The right rows of a longer sweep still fit L1 beside the strip.
        2 * SWEEP_TERMS
    } else {
        SWEEP_TERMS
    };

    (kc, mc as u16, nc as u16)
}

/// `(kc, mc, nc)` for packed right panels read against left rows.
fn panel_tiles(shape: WholeShape, budget: CacheBudget) -> (u16, u16, u16) {
    let bytes = u64::from(budget.element_bytes.max(1));
    let (mr, nr) = microkernel_for_bytes(IsaLane::Avx2, budget.element_bytes);
    let (strip, tile) = (u64::from(mr), u64::from(nr));
    let l1 = budget.l1_bytes.unwrap_or(L1_DEFAULT);
    let l2 = budget.l2_bytes.unwrap_or(L2_DEFAULT);

    // One right panel stays in half of L1 while every left strip of a block streams past.
    let deepest = ((l1 / 2) / (tile * bytes) / 8 * 8).clamp(8, 512);
    let kc = balanced(shape.k as u64, deepest, 8);

    // A block's left rows are reread for every right panel: an eighth of L2 holds them
    // beside the right pack and the output.
    let mc = ((l2 / 8) / (kc * bytes) / strip * strip).clamp(4 * strip, 510);

    // The right pack is reread for every row block, so half of L2 holds it. A known
    // last-level cache holds at least 512 columns of it for this worker when L2 is too
    // small to; with none detected the window stays within L2.
    let narrowest = if budget.l3_bytes.is_some() { 512 } else { tile };
    let widest = ((l2 / 2) / (deepest * bytes) / tile * tile).clamp(narrowest, 4096);
    let nc = balanced(shape.columns as u64, widest, tile);

    (kc as u16, mc as u16, nc as u16)
}

/// The smallest multiple of `unit` that covers `extent` in as few blocks as `limit` allows.
fn balanced(extent: u64, limit: u64, unit: u64) -> u64 {
    let blocks = extent.div_ceil(limit).max(1);
    extent
        .div_ceil(blocks)
        .next_multiple_of(unit)
        .clamp(unit, limit)
}

const _: () = {
    const fn assert_copy_hash<T: Copy + Eq + PartialEq + core::hash::Hash + core::fmt::Debug>() {}
    assert_copy_hash::<TileFeed>();
    assert_copy_hash::<WholeShape>();
};
