//! One-column contractions: every F32 and F64 product with a single output column.
//!
//! A dot product, a matrix-vector product and any `[.., M, K] @ [.., K, 1]` product give
//! each output one column of K terms. A single ascending-K chain binds such an output to
//! the latency of one FMA per term, so these outputs are the canonical sum tree over their
//! K products with fused leaves instead (`crate::operation::numerics`): within a block of
//! terms, lane `j` takes the terms congruent to `j` in ascending order as
//! `fma(left, right, lane)`, lane zero from `+0.0` as a chain starts and the others from
//! `-0.0`, which a sum is unchanged by; the lanes fold by halves, and blocks combine on
//! the tree's binary counter. Every leaf, layout and team size evaluates that same tree, so
//! none of them changes a result bit.

use crate::error::TensorError;
use crate::kernel::{AHEAD_BOTH, AHEAD_LEFT, KernelCall, KernelConfiguration};
use crate::ops::shared::canonical::{self, STACK, finish, push};
use crate::ops::shared::cpu::Offsets;
use crate::ops::shared::simd::{CpuFeatures, Isa};

use super::batch::BatchAxes;
use super::kernels::cpu::partition_tiles;
use super::kernels::gemm::Gemm;
use super::kernels::microkernel::{GemmElement, MicroPanel};

/// Bytes in the tree's lane row, for every element width.
pub(super) const LANE_ROW_BYTES: usize = canonical::LANES * size_of::<f32>();

/// Bytes in a leaf block of the tree, for every element width.
pub(super) const BLOCK_BYTES: usize = canonical::BLOCK * size_of::<f32>();

const _: () = assert!(BLOCK_BYTES as u64 == crate::kernel::COLUMN_BLOCK_BYTES);
const _: () = assert!(canonical::LANES_F64 == lane_row::<f64>());
const _: () = assert!(canonical::BLOCK_F64 == block_terms::<f64>());

/// Outputs summed into a stack buffer at a time when they cannot be written in place.
const CHUNK: usize = 128;

/// Widest lane row of any element.
const LANE_ROW_MAX: usize = LANE_ROW_BYTES / size_of::<f32>();

/// Lanes in the tree's lane row for `T`.
#[inline(always)]
pub(super) const fn lane_row<T>() -> usize {
    LANE_ROW_BYTES / size_of::<T>()
}

/// Terms in one leaf block of `T`.
#[inline(always)]
pub(super) const fn block_terms<T>() -> usize {
    BLOCK_BYTES / size_of::<T>()
}

/// Rows of one matrix against one right vector. Strides are in bytes.
#[derive(Clone, Copy)]
pub(crate) struct ColumnRows<T> {
    /// First K term of the first row.
    pub(super) left: *const T,
    pub(super) left_row: isize,
    pub(super) left_term: isize,
    /// First K term of the right vector.
    pub(super) right: *const T,
    pub(super) right_term: isize,
    pub(super) terms: usize,
    // Only the x86 column kernel prefetches; gating it would touch every construction site.
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub(super) ahead: Ahead,
}

/// The operands a leaf asks the cache for ahead of its loads.
///
/// Operands that fit L2 are served by the hardware streams, and operands beyond the
/// last-level cache are bound by memory bandwidth, where asking ahead only adds loads. In
/// between, a leaf that asks a page ahead keeps the last-level cache answering before its
/// loads arrive. The choice never changes a result bit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Ahead {
    None = 0,
    /// The left rows stream; the right vector stays in L2.
    Left = 1,
    /// Both operands stream: two K vectors do not fit L2.
    Both = 2,
}

impl Ahead {
    /// The choice the call's schedule carries in its row-tile field
    /// (`crate::kernel::configuration`): one column has no row tiles.
    fn of(configuration: Option<KernelConfiguration>) -> Self {
        match configuration.map(|configuration| configuration.tile_m()) {
            Some(AHEAD_LEFT) => Self::Left,
            Some(AHEAD_BOTH) => Self::Both,
            _ => Self::None,
        }
    }
}

/// The code that evaluates the tree's fixed lane assignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Leaf {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    /// The scalar leaf compiled with `fma`, so each term is one `vfmadd` instruction.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    ScalarFma,
    Scalar,
}

impl Leaf {
    fn select(isa: Isa, features: CpuFeatures) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match isa {
                Isa::Avx2 | Isa::Avx512 if features.avx2() && features.fma() => Self::Avx2,
                _ if features.fma() => Self::ScalarFma,
                _ => Self::Scalar,
            }
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = (isa, features);
            Self::Scalar
        }
    }
}

/// One call's product: the geometry, the leaf that runs it and, for a batched product,
/// its batch axes.
pub(super) struct Product<'a> {
    pub(super) gemm: Gemm,
    leaf: Leaf,
    pub(super) ahead: Ahead,
    pub(super) axes: Option<&'a BatchAxes>,
}

/// Runs a product with one output column: every matrix of the batch, on the call's team.
///
/// Workers take contiguous runs of the batch's flattened rows, so a team writes disjoint
/// outputs and shares nothing else. A product with fewer outputs than workers shares each
/// output's terms instead (`super::column_split`).
pub(super) fn run<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
    gemm: &Gemm,
) -> Result<(), TensorError> {
    debug_assert_eq!(gemm.n, 1);
    let gemm = Gemm {
        out: call.outputs()[0].as_mut_ptr(),
        ..*gemm
    };

    // An unbatched product, the common case, maps no batch axes.
    let axes = (gemm.batch_rank != 0).then(|| BatchAxes::of(&gemm, call));
    let matrices = axes.as_ref().map_or(1, |axes| axes.count);
    let jobs = matrices.saturating_mul(gemm.rows);
    let product = Product {
        gemm,
        leaf: Leaf::select(isa, call.cpu_features()),
        ahead: Ahead::of(call.configuration()),
        axes: axes.as_ref(),
    };
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;

    if workers <= 1 || jobs == 0 {
        product.share::<T>((0, jobs));
        return Ok(());
    }

    if jobs < workers {
        return super::column_split::run::<T>(&product, call, (jobs, workers));
    }

    call.run_ranked(workers, |rank| {
        if rank < workers {
            product.share::<T>(partition_tiles(jobs, rank, workers));
        }
    })
}

impl Product<'_> {
    /// Flattened batch rows `jobs.0 .. jobs.1`.
    pub(super) fn share<T: GemmElement>(&self, jobs: (usize, usize)) {
        let rows = self.gemm.rows;
        let (mut job, end) = jobs;

        let Some(axes) = self.axes else {
            let bases = Offsets {
                left: self.gemm.left_off,
                right: self.gemm.right_off,
                out: self.gemm.out_off,
            };
            // SAFETY: the one matrix's jobs are its rows, and no other share holds them.
            unsafe { self.matrix::<T>(bases, (job, end - job)) };
            return;
        };

        while job < end {
            let row = job % rows;
            let count = (rows - row).min(end - job);
            let bases = axes.offsets(&self.gemm, job / rows);
            // SAFETY: the rows are inside the matrix the call proved at these offsets, and
            // no other share holds them.
            unsafe { self.matrix::<T>(bases, (row, count)) };
            job += count;
        }
    }

    /// Rows `rows.0 .. rows.0 + rows.1` of the matrix at `bases`.
    ///
    /// # Safety
    /// The operands span the matrix at `bases` and the geometry's strides, and nothing else
    /// reads or writes these rows' outputs.
    unsafe fn matrix<T: GemmElement>(&self, bases: Offsets, rows: (usize, usize)) {
        let gemm = &self.gemm;
        let (first, count) = rows;
        let run = ColumnRows::<T> {
            left: gemm
                .left
                .wrapping_add(bases.left)
                .wrapping_offset(first as isize * gemm.left_row)
                .cast(),
            left_row: gemm.left_row,
            left_term: gemm.left_k,
            right: gemm.right.wrapping_add(bases.right).cast(),
            right_term: gemm.right_k,
            terms: gemm.k,
            ahead: self.ahead,
        };

        // SAFETY: the caller proved the rows and their exclusive outputs.
        unsafe {
            if gemm.epilogue.is_null() && (count == 1 || gemm.out_row == T::BYTES as isize) {
                // Adjacent outputs take the sums directly and are finished in place.
                let out = gemm
                    .out
                    .wrapping_add(bases.out)
                    .wrapping_offset(first as isize * gemm.out_row)
                    .cast::<T>();
                self.sums(&run, (out, count));
                self.finish_adjacent(out, rows);
                return;
            }

            let mut sums = [T::ZERO; CHUNK];
            let mut done = 0usize;
            while done < count {
                let chunk = (count - done).min(CHUNK);
                let part = ColumnRows {
                    left: run.left.wrapping_byte_offset(done as isize * gemm.left_row),
                    ..run
                };
                self.sums(&part, (sums.as_mut_ptr(), chunk));
                for (index, &sum) in sums[..chunk].iter().enumerate() {
                    self.publish((bases.out, first + done + index), sum);
                }
                done += chunk;
            }
        }
    }

    /// Tree sums of `out.1` rows of `run`, to adjacent slots at `out.0`.
    ///
    /// # Safety
    /// The run's operands hold its terms at its strides, and `out.0` has room for `out.1`
    /// elements nothing else touches.
    #[inline]
    pub(super) unsafe fn sums<T: GemmElement>(&self, run: &ColumnRows<T>, out: (*mut T, usize)) {
        let (sums, count) = out;
        // SAFETY: `Leaf::select` proved each leaf's host features; the caller proved the run.
        unsafe {
            match self.leaf {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Leaf::Avx2 => T::column(run, sums, count),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Leaf::ScalarFma => rows_scalar_fma(run, sums, count),
                Leaf::Scalar => rows_scalar(run, sums, count),
            }
        }
    }

    /// The bias of output row `row`, when the call has one: the same element for every row
    /// (a stride of zero) or, when the rows are a projection's features (`super::orient`),
    /// each row's own.
    ///
    /// # Safety
    /// A non-null bias addresses an initialized element for every row at its stride.
    #[inline(always)]
    unsafe fn bias<T: GemmElement>(&self, row: usize) -> Option<T> {
        let gemm = &self.gemm;
        if gemm.bias.is_null() {
            return None;
        }

        // SAFETY: the caller's proof.
        Some(unsafe {
            gemm.bias
                .wrapping_add(gemm.bias_off)
                .wrapping_offset(row as isize * gemm.bias_stride)
                .cast::<T>()
                .read()
        })
    }

    /// Gives adjacent outputs that hold their tree sums the published NaN bits and the bias.
    ///
    /// # Safety
    /// `out` holds the initialized outputs of rows `rows.0 .. rows.0 + rows.1`, which
    /// nothing else touches.
    #[inline]
    unsafe fn finish_adjacent<T: GemmElement>(&self, out: *mut T, rows: (usize, usize)) {
        let gemm = &self.gemm;
        let (first, count) = rows;
        if !gemm.finish_nan && gemm.bias.is_null() {
            return;
        }

        for index in 0..count {
            // SAFETY: the caller proved the outputs, and the call each row's bias.
            unsafe {
                let slot = out.add(index);
                let mut value = slot.read();
                if gemm.finish_nan {
                    value = value.finish();
                }
                if let Some(bias) = self.bias::<T>(first + index) {
                    value = value + bias;
                }
                slot.write(value);
            }
        }
    }

    /// Publishes one output through the call's epilogue or to its strided slot.
    ///
    /// # Safety
    /// Row `slot.1` of the matrix whose output starts at byte `slot.0` is an output nothing
    /// else touches.
    pub(super) unsafe fn publish<T: GemmElement>(&self, slot: (usize, usize), sum: T) {
        let (base, row) = slot;
        let gemm = &self.gemm;
        let panel = MicroPanel::<T> {
            epilogue: gemm.epilogue,
            finish_nan: gemm.finish_nan,
            packed_a: std::ptr::null(),
            packed_b: std::ptr::null(),
            a_stride: 0,
            b_stride: 0,
            out: gemm.out,
            c_row: gemm.out_row,
            c_col: gemm.out_n,
            c_base: base,
            row0: row,
            col0: 0,
            mr: 1,
            nr: 1,
            kc: gemm.k,
            load_c: false,
        };

        // SAFETY: the caller proved the output element; its bias is one add after the
        // tree, which rounds separately.
        unsafe {
            T::store_one(panel, sum);

            if let Some(bias) = self.bias::<T>(row) {
                let slot = gemm
                    .out
                    .wrapping_add(base)
                    .wrapping_offset(row as isize * gemm.out_row)
                    .cast::<T>();
                slot.write(slot.read() + bias);
            }
        }
    }
}

/// The vector leaf for a run, by where its K terms and its outputs are adjacent.
///
/// # Safety
/// AVX2 and FMA3 are present. The run's operands hold its terms at its strides, and `sums`
/// has room for `count` elements nothing else touches.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(super) unsafe fn vector_rows<T>(run: &ColumnRows<T>, sums: *mut T, count: usize)
where
    T: GemmElement + super::kernels::lanes_avx2::Avx2Lanes,
{
    let size = size_of::<T>() as isize;
    let left_adjacent = run.left_term == size || run.terms == 1;
    let right_adjacent = run.right_term == size || run.terms == 1;

    // SAFETY: each kernel's layout condition is checked here; the rest is the caller's.
    unsafe {
        if run.terms == 1 && run.left_row == size && count > 1 {
            super::kernels::column_across_avx2::single_term(run, sums, count);
        } else if left_adjacent && right_adjacent {
            super::kernels::column_avx2::rows(run, sums, count);
        } else if !left_adjacent && run.left_row == size && count > 1 {
            super::kernels::column_across_avx2::across(run, sums, count);
        } else {
            super::kernels::column_avx2::rows_gathered(run, sums, count);
        }
    }
}

/// One block of one output on any strides: the tree as it is defined.
///
/// # Safety
/// `row` and the run's right vector hold terms `span.0 .. span.0 + span.1` at the run's
/// strides.
#[inline(always)]
unsafe fn block_scalar<T: GemmElement>(
    run: &ColumnRows<T>,
    row: *const T,
    span: (usize, usize),
) -> T {
    let (first, count) = span;
    let width = lane_row::<T>();
    let mut lanes = [T::IDENTITY; LANE_ROW_MAX];
    lanes[0] = T::ZERO;

    for index in 0..count {
        let term = (first + index) as isize;
        // SAFETY: the caller proved the block's terms.
        let (left, right) = unsafe {
            (
                row.byte_offset(term * run.left_term).read(),
                run.right.byte_offset(term * run.right_term).read(),
            )
        };
        let lane = &mut lanes[index % width];
        *lane = left.mul_add(right, *lane);
    }

    let mut half = width / 2;
    while half >= 1 {
        for index in 0..half {
            lanes[index] = lanes[index] + lanes[index + half];
        }
        half /= 2;
    }

    lanes[0]
}

/// Tree sums of `count` rows with the scalar leaf.
///
/// # Safety
/// Every row and the right vector hold `terms` initialized elements at the run's strides,
/// and `sums` has room for `count` elements nothing else touches.
#[inline(always)]
pub(super) unsafe fn rows_scalar<T: GemmElement>(run: &ColumnRows<T>, sums: *mut T, count: usize) {
    let size = block_terms::<T>();

    for index in 0..count {
        // SAFETY: the caller proved every row and output.
        unsafe {
            let row = run.left.byte_offset(index as isize * run.left_row);
            if run.terms <= size {
                sums.add(index)
                    .write(block_scalar(run, row, (0, run.terms)));
                continue;
            }

            let mut stack = [T::ZERO; STACK];
            let mut occupied = 0u64;
            let mut term = 0usize;
            while term < run.terms {
                let terms = (run.terms - term).min(size);
                push(
                    &mut stack,
                    &mut occupied,
                    block_scalar(run, row, (term, terms)),
                );
                term += terms;
            }
            sums.add(index).write(finish(&stack, occupied));
        }
    }
}

/// [`rows_scalar`] compiled with `fma`.
///
/// # Safety
/// As for [`rows_scalar`]; FMA3 is present.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn rows_scalar_fma<T: GemmElement>(run: &ColumnRows<T>, sums: *mut T, count: usize) {
    // SAFETY: the caller's proof.
    unsafe { rows_scalar(run, sums, count) }
}

#[cfg(test)]
mod tests;
