//! Packed F32 normalization adjoints: staged F64 blocks, canonical sums, one output pass.
//!
//! Every element keeps the scalar formula (one IEEE F64 operation at a time, no fused
//! multiply-add), and every sum is the canonical 32-lane, 512-element tree, so each ISA and each
//! team size gives the same bits. The loops are plain element loops compiled once per ISA.

use std::mem::MaybeUninit;

use crate::ops::layer_norm::vector::Pair;
use crate::ops::shared::canonical::{
    BLOCK_F64, ContiguousLeafF64, LANES_F64, LeafKind, contiguous_block_f64, reduce_blocks,
};
use crate::ops::shared::normalization::cpu::canonical_nan;

/// Columns one parameter-gradient job owns: its 32 lane rows fit the first-level cache.
pub(super) const TILE: usize = 64;

/// The output cotangent: packed row-major elements, or one value broadcast to every element.
#[derive(Clone, Copy)]
pub(super) enum Seed {
    Packed(*const f32),
    Uniform(f32),
}

/// Saved forward statistics: one `(mean, reciprocal deviation)` pair per row.
#[derive(Clone, Copy)]
pub(super) struct Statistics(pub(super) *const f64);

impl Statistics {
    #[inline(always)]
    pub(super) fn get(self, row: usize) -> (f64, f64) {
        // SAFETY: row is within the captured `[rows, 2]` F64 output.
        unsafe { (self.0.add(row * 2).read(), self.0.add(row * 2 + 1).read()) }
    }
}

/// One input-gradient row. Every pointer is the base of a packed operand.
#[derive(Clone, Copy)]
pub(super) struct InputRow {
    pub seed: Seed,
    pub source: *const f32,
    pub weight: Option<*const f32>,
    pub destination: *mut f32,
    pub statistics: Statistics,
    pub extent: usize,
    pub row: usize,
    pub layer: bool,
    pub kind: LeafKind,
}

/// One block of rows by one tile of columns of a parameter gradient.
#[derive(Clone, Copy)]
pub(super) struct ColumnJob {
    pub seed: Seed,
    /// The saved input and its statistics for the weight gradient; `None` sums the seed (bias).
    pub source: Option<(*const f32, Statistics)>,
    /// `[blocks, extent]` block sums, written by disjoint jobs.
    pub partial: *mut f64,
    pub rows: usize,
    pub extent: usize,
    pub job: usize,
    pub kind: LeafKind,
}

impl InputRow {
    /// The same operands at row `row`.
    #[inline]
    pub(super) const fn at(self, row: usize) -> Self {
        Self { row, ..self }
    }
}

impl ColumnJob {
    /// The same operands at job `job`.
    #[inline]
    pub(super) const fn at(self, job: usize) -> Self {
        Self { job, ..self }
    }
}

// SAFETY: the realized immutable leases and the exclusive outputs outlive the joined workers.
unsafe impl Send for InputRow {}
// SAFETY: rows read shared initialized operands and write disjoint destination rows.
unsafe impl Sync for InputRow {}
// SAFETY: the realized immutable leases and the partial buffer outlive the joined workers.
unsafe impl Send for ColumnJob {}
// SAFETY: jobs read shared initialized operands and write disjoint partial spans.
unsafe impl Sync for ColumnJob {}

/// Writes one input-gradient row.
///
/// # Safety
/// Every pointer of `row` covers its packed operand through row `row.row`, the destination row
/// is exclusive, and the host supports the ISA of `row.kind`.
pub(super) unsafe fn input_row(row: InputRow) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match row.kind {
        // SAFETY: the caller proved AVX-512F and the row spans.
        LeafKind::Avx512 => return unsafe { input_row_avx512(row) },
        // SAFETY: the caller proved AVX2 and the row spans.
        LeafKind::Avx2 => return unsafe { input_row_avx2(row) },
        LeafKind::Sse | LeafKind::Scalar => {}
    }

    // SAFETY: the caller proved the row spans; this body needs no optional ISA.
    unsafe { input_row_body(row) }
}

/// Writes the block sums of one parameter-gradient job.
///
/// # Safety
/// Every pointer of `job` covers its packed operand, the job's partial span is exclusive, and the
/// host supports the ISA of `job.kind`.
pub(super) unsafe fn column_job(job: ColumnJob) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match job.kind {
        // SAFETY: the caller proved AVX-512F and the job spans.
        LeafKind::Avx512 => return unsafe { column_job_avx512(job) },
        // SAFETY: the caller proved AVX2 and the job spans.
        LeafKind::Avx2 => return unsafe { column_job_avx2(job) },
        LeafKind::Sse | LeafKind::Scalar => {}
    }
    // Other targets have only the portable body, so the job's ISA is not consulted.
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = job.kind;

    // SAFETY: the caller proved the job spans; this body needs no optional ISA.
    unsafe { column_job_body(job) }
}

macro_rules! isa_entries {
    ($input:ident, $columns:ident, $feature:literal) => {
        /// # Safety
        /// As [`input_row`], and the host has these features.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $input(row: InputRow) {
            // SAFETY: the caller proved the row spans.
            unsafe { input_row_body(row) }
        }

        /// # Safety
        /// As [`column_job`], and the host has these features.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $columns(job: ColumnJob) {
            // SAFETY: the caller proved the job spans.
            unsafe { column_job_body(job) }
        }
    };
}

isa_entries!(input_row_avx2, column_job_avx2, "avx2");
isa_entries!(input_row_avx512, column_job_avx512, "avx512f");

/// `seed * weight` in F64 for `count` elements from `start` of one row, written to `staged`.
///
/// # Safety
/// The row's seed and weight spans cover `start + count` elements, and `staged` has `count`
/// exclusive slots.
#[inline(always)]
unsafe fn stage_weighted(row: InputRow, (start, count): (usize, usize), staged: *mut f64) {
    let origin = row.row * row.extent + start;

    // SAFETY: the caller proved every packed span through `start + count` and the staging slots.
    unsafe {
        match (row.seed, row.weight) {
            (Seed::Packed(seed), Some(weight)) => {
                for index in 0..count {
                    staged.add(index).write(
                        f64::from(seed.add(origin + index).read_unaligned())
                            * f64::from(weight.add(start + index).read_unaligned()),
                    );
                }
            }
            (Seed::Packed(seed), None) => {
                for index in 0..count {
                    staged
                        .add(index)
                        .write(f64::from(seed.add(origin + index).read_unaligned()));
                }
            }
            (Seed::Uniform(seed), Some(weight)) => {
                let seed = f64::from(seed);
                for index in 0..count {
                    staged
                        .add(index)
                        .write(seed * f64::from(weight.add(start + index).read_unaligned()));
                }
            }
            (Seed::Uniform(seed), None) => {
                let seed = f64::from(seed);
                for index in 0..count {
                    staged.add(index).write(seed);
                }
            }
        }
    }
}

/// One staged F64 block; a body initializes the prefix it reads.
type Staging = [MaybeUninit<f64>; BLOCK_F64];

/// The canonical leaf sum of `count` staged values.
///
/// # Safety
/// `values` addresses `count` initialized F64 values, at most one block.
#[inline(always)]
unsafe fn block_sum(values: *const f64, count: usize, kind: LeafKind) -> f64 {
    contiguous_block_f64(ContiguousLeafF64 {
        ptr: values,
        count,
        block: 0,
        kind,
    })
}

/// # Safety
/// As [`input_row`]; the caller's target features cover `row.kind`.
#[inline(always)]
unsafe fn input_row_body(row: InputRow) {
    let extent = row.extent;
    let (mean, rstd) = row.statistics.get(row.row);
    // SAFETY: the packed source covers this row.
    let source = unsafe { row.source.add(row.row * extent) };
    let mut weighted_block: Staging = [MaybeUninit::uninit(); BLOCK_F64];
    let mut product_block: Staging = [MaybeUninit::uninit(); BLOCK_F64];
    let weighted = weighted_block.as_mut_ptr().cast::<f64>();
    let product = product_block.as_mut_ptr().cast::<f64>();

    let totals = reduce_blocks((0, extent.div_ceil(BLOCK_F64)), |block| {
        let start = block * BLOCK_F64;
        let count = (extent - start).min(BLOCK_F64);

        // SAFETY: this block is inside the row, and both stagings hold one block.
        unsafe {
            stage_weighted(row, (start, count), weighted);
            for index in 0..count {
                let value = f64::from(source.add(start + index).read_unaligned());
                product
                    .add(index)
                    .write(weighted.add(index).read() * ((value - mean) * rstd));
            }

            Pair(
                block_sum(weighted, count, row.kind),
                block_sum(product, count, row.kind),
            )
        }
    });

    let average = if row.layer {
        totals.0 / extent as f64
    } else {
        0.0
    };
    let average_product = totals.1 / extent as f64;
    // SAFETY: the destination row is exclusive and inside the packed output.
    let destination = unsafe { row.destination.add(row.row * extent) };

    let mut start = 0;
    while start < extent {
        let count = (extent - start).min(BLOCK_F64);

        // SAFETY: this block is inside the source row and the exclusive destination row.
        unsafe {
            stage_weighted(row, (start, count), weighted);
            for index in 0..count {
                let value = f64::from(source.add(start + index).read_unaligned());
                let unit = (value - mean) * rstd;
                let result = (weighted.add(index).read() - average - unit * average_product) * rstd;
                destination
                    .add(start + index)
                    .write_unaligned(canonical_nan(result as f32));
            }
        }

        start += count;
    }
}

/// # Safety
/// As [`column_job`]; the caller's target features cover `job.kind`.
#[inline(always)]
unsafe fn column_job_body(job: ColumnJob) {
    let extent = job.extent;
    let tiles = extent.div_ceil(TILE);
    let (block, tile) = (job.job / tiles, job.job % tiles);
    let first = tile * TILE;
    let width = (extent - first).min(TILE);
    let start = block * BLOCK_F64;
    let limit = job.rows.min(start + BLOCK_F64);

    // Lane `l` of this block owns the rows `r ≡ l (mod 32)`, one `width`-column row each.
    let mut storage = [MaybeUninit::<f64>::uninit(); LANES_F64 * TILE];
    let lanes = storage.as_mut_ptr().cast::<f64>();
    // SAFETY: the storage holds `LANES_F64 * width` F64 slots, and zero is a valid F64.
    unsafe { lanes.write_bytes(0, LANES_F64 * width) };

    for row in start..limit {
        // SAFETY: the lane row is inside the zeroed storage.
        let lane = unsafe { lanes.add(((row - start) % LANES_F64) * width) };
        let origin = row * extent + first;

        // SAFETY: the caller proved every packed span covers `rows * extent` elements.
        unsafe {
            match (job.seed, job.source) {
                (Seed::Packed(seed), Some((source, statistics))) => {
                    let (mean, rstd) = statistics.get(row);
                    for index in 0..width {
                        let value = f64::from(source.add(origin + index).read_unaligned());
                        let unit = ((value - mean) * rstd) as f32;
                        let seed = f64::from(seed.add(origin + index).read_unaligned());
                        lane.add(index)
                            .write(lane.add(index).read() + seed * f64::from(unit));
                    }
                }
                (Seed::Uniform(seed), Some((source, statistics))) => {
                    let (mean, rstd) = statistics.get(row);
                    let seed = f64::from(seed);
                    for index in 0..width {
                        let value = f64::from(source.add(origin + index).read_unaligned());
                        let unit = ((value - mean) * rstd) as f32;
                        lane.add(index)
                            .write(lane.add(index).read() + seed * f64::from(unit));
                    }
                }
                (Seed::Packed(seed), None) => {
                    for index in 0..width {
                        let seed = f64::from(seed.add(origin + index).read_unaligned());
                        lane.add(index).write(lane.add(index).read() + seed);
                    }
                }
                (Seed::Uniform(seed), None) => {
                    let seed = f64::from(seed);
                    for index in 0..width {
                        lane.add(index).write(lane.add(index).read() + seed);
                    }
                }
            }
        }
    }

    let mut span = LANES_F64 / 2;
    while span >= 1 {
        for index in 0..span * width {
            // SAFETY: both lane rows are inside the initialized storage.
            unsafe {
                lanes
                    .add(index)
                    .write(lanes.add(index).read() + lanes.add(span * width + index).read());
            }
        }
        span /= 2;
    }

    for index in 0..width {
        // SAFETY: lane row 0 is initialized, and this job owns columns `first..first + width`
        // of its block's partial row.
        unsafe {
            job.partial
                .add(block * extent + first + index)
                .write(lanes.add(index).read());
        }
    }
}

/// The canonical sum over row blocks of one column, rounded to F32.
///
/// # Safety
/// `partial` holds `blocks * extent` initialized block sums.
pub(super) unsafe fn column_total(
    partial: *const f64,
    (blocks, extent): (usize, usize),
    column: usize,
) -> f32 {
    let total = reduce_blocks((0, blocks), |block| {
        // SAFETY: the caller proved the `[blocks, extent]` partial buffer.
        unsafe { partial.add(block * extent + column).read() }
    });

    canonical_nan(total as f32)
}
