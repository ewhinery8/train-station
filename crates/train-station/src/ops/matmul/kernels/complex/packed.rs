//! Split-component cache panels, owned by disjoint batch/column jobs.

use std::ops::Neg;

use crate::dtype::{C64, C128, Complex};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::memory::AllocationRequest;
use crate::ops::matmul::Matmul;
use crate::runtime::MemoryKind;

pub(super) const ROW_BLOCK: usize = 16;
pub(super) const COLUMN_BLOCK: usize = 32;
pub(super) const INNER_BLOCK: usize = 64;
pub(super) const ROWS: usize = 4;
pub(super) const COLUMNS: usize = 8;
const PANEL_ELEMENTS: usize = (ROW_BLOCK + COLUMN_BLOCK) * INNER_BLOCK;

pub(super) trait PackedComplex: Complex {
    type Component: Copy + Neg<Output = Self::Component>;
    fn split(self) -> (Self::Component, Self::Component);
    fn join(real: Self::Component, imaginary: Self::Component) -> Self;
    /// # Safety
    /// Full-width initialized panels and exclusive sums; ISA 1 needs SSE2/FMA, ISA 2 AVX2/FMA.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn vector<const ISA: u8>(tile: Tile<'_, Self>);
}

macro_rules! complex_element {
    ($complex:ty, $component:ty, $vector:ident) => {
        impl PackedComplex for $complex {
            type Component = $component;

            #[inline(always)]
            fn split(self) -> ($component, $component) {
                (self.re, self.im)
            }

            #[inline(always)]
            fn join(real: $component, imaginary: $component) -> Self {
                Self::new(real, imaginary)
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            #[inline]
            unsafe fn vector<const ISA: u8>(tile: Tile<'_, Self>) {
                // SAFETY: the caller establishes the vector tile and feature contract.
                unsafe { super::packed_vector::$vector::<ISA>(tile) };
            }
        }
    };
}

complex_element!(C64, f32, c64);
complex_element!(C128, f64, c128);

#[inline]
pub(super) const fn scratch_bytes(width: usize, workers: usize) -> usize {
    PANEL_ELEMENTS * width * workers
}

#[inline]
pub(super) const fn lane_count(isa: u8, width: usize) -> usize {
    match isa {
        0 => 1,
        1 => 32 / width,
        _ => 64 / width,
    }
}

pub(super) fn run<C: PackedComplex, const ISA: u8>(
    call: &mut KernelCall<'_>,
    attributes: &Matmul,
) -> Result<(), TensorError> {
    let (left, right) = (call.inputs()[0], call.inputs()[1]);
    let output = call.outputs()[0].spec().layout;

    if output.numel() == 0 {
        return Ok(());
    }

    let axes = crate::ops::matmul::axes::normalized_axes(
        left.spec().layout.shape(),
        right.spec().layout.shape(),
    );
    let (Some(pool), Some(device)) = (call.pool(), call.device()) else {
        return super::run::<C, false>(call, attributes);
    };

    if axes.k == 0 {
        return super::run::<C, false>(call, attributes);
    }

    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);
    let locality = call
        .grant()
        .map_or(crate::memory::NumaLocation::Unknown, |grant| {
            grant.numa_location()
        });
    let scratch = pool.checkout_preferred(
        &AllocationRequest {
            kind: MemoryKind::Host,
            bytes: scratch_bytes(size_of::<C>(), workers),
            alignment: 64,
            device,
        },
        locality,
    )?;
    let scratch_base = scratch.as_ptr() as usize;
    let prefix = axes.left_batch.len().max(axes.right_batch.len());

    let work = super::Work {
        left: left.as_ptr(),
        right: right.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        left_layout: left.spec().layout,
        right_layout: right.spec().layout,
        shape: &output.shape()[..prefix],
        axes,
        conjugation: (attributes.conjugate_left, attributes.conjugate_right),
    };
    let jobs = work.shape.iter().product::<usize>() * work.axes.n.div_ceil(COLUMN_BLOCK);

    call.run_ranked(workers, |rank| {
        let panels = (scratch_base + rank * scratch_bytes(size_of::<C>(), 1)) as *mut C::Component;
        for job in rank * jobs / workers..(rank + 1) * jobs / workers {
            // SAFETY: this rank owns these panels and entire, disjoint output column blocks.
            unsafe { column_job::<C, ISA>(&work, panels, job) };
        }
    })
}

/// One native-component panel. Logical elements occupy `inner * stride + major`.
struct Panel<T> {
    real: *mut T,
    imaginary: *mut T,
    stride: usize,
}

impl<T> Panel<T> {
    /// # Safety
    /// `base` spans two exclusive `stride * INNER_BLOCK` component planes.
    unsafe fn new(base: *mut T, stride: usize) -> Self {
        Self {
            real: base,
            // SAFETY: caller established both planes' backing span.
            imaginary: unsafe { base.add(stride * INNER_BLOCK) },
            stride,
        }
    }
}

/// # Safety
/// `scratch` spans this rank's exclusive panels; `job` owns a complete output column block.
unsafe fn column_job<C: PackedComplex, const ISA: u8>(
    work: &super::Work<'_>,
    scratch: *mut C::Component,
    job: usize,
) {
    let blocks = work.axes.n.div_ceil(COLUMN_BLOCK);
    let (batch, column) = (job / blocks, job % blocks * COLUMN_BLOCK);
    let columns = (work.axes.n - column).min(COLUMN_BLOCK);

    let left_base = super::batch_offset(
        work.left_layout,
        work.axes.left_batch.len(),
        (work.shape, batch),
    );
    let right_base = super::batch_offset(
        work.right_layout,
        work.axes.right_batch.len(),
        (work.shape, batch),
    );

    let (left_row, left_inner) = crate::ops::matmul::kernels::gemm::setup::left_matrix_strides(
        work.left_layout,
        work.axes.left_vector,
    );
    let (right_column, right_inner) =
        crate::ops::matmul::kernels::gemm::setup::right_matrix_strides(
            work.right_layout,
            work.axes.right_vector,
        );

    // SAFETY: scratch contains both split panels, with fixed block capacities.
    let (left, right) = unsafe {
        (
            Panel::new(scratch, ROW_BLOCK),
            Panel::new(scratch.add(2 * ROW_BLOCK * INNER_BLOCK), COLUMN_BLOCK),
        )
    };

    for inner in (0..work.axes.k).step_by(INNER_BLOCK) {
        let count = (work.axes.k - inner).min(INNER_BLOCK);
        let right_live = crate::ops::matmul::kernels::pack::LiveMatrix {
            base: work
                .right
                .wrapping_add(right_base)
                .wrapping_offset(column as isize * right_column + inner as isize * right_inner),
            row_stride: right_column,
            col_stride: right_inner,
        };
        // SAFETY: live coordinates span `columns * count`; right's capacity is fixed above.
        unsafe { pack::<C>(&right, right_live, (columns, count, work.conjugation.1)) };

        for row in (0..work.axes.rows).step_by(ROW_BLOCK) {
            let rows = (work.axes.rows - row).min(ROW_BLOCK);
            let left_live = crate::ops::matmul::kernels::pack::LiveMatrix {
                base: work
                    .left
                    .wrapping_add(left_base)
                    .wrapping_offset(row as isize * left_row + inner as isize * left_inner),
                row_stride: left_row,
                col_stride: left_inner,
            };
            // SAFETY: left's live window and scratch capacity cover this row block.
            unsafe { pack::<C>(&left, left_live, (rows, count, work.conjugation.0)) };

            let block = Block {
                batch,
                row,
                column,
                rows,
                columns,
                count,
                load: inner != 0,
            };
            // SAFETY: initialized split panels and this job's exclusive output block.
            unsafe { micro_tiles::<C, ISA>(work, (&left, &right), block) };
        }
    }
}

/// # Safety
/// The live major/inner coordinates are initialized; the panel exclusively spans that window.
unsafe fn pack<C: PackedComplex>(
    panel: &Panel<C::Component>,
    live: crate::ops::matmul::kernels::pack::LiveMatrix,
    (major, inner, conjugate): (usize, usize, bool),
) {
    for index in 0..inner {
        for lane in 0..major {
            let source = live.base.wrapping_offset(
                lane as isize * live.row_stride + index as isize * live.col_stride,
            );
            // SAFETY: validated live element and exclusive panel slot; padding is never read.
            unsafe {
                let (real, imaginary) = source.cast::<C>().read_unaligned().split();
                panel.real.add(index * panel.stride + lane).write(real);
                panel
                    .imaginary
                    .add(index * panel.stride + lane)
                    .write(if conjugate { -imaginary } else { imaginary });
            }
        }
    }
}

struct Block {
    batch: usize,
    row: usize,
    column: usize,
    rows: usize,
    columns: usize,
    count: usize,
    load: bool,
}

/// Packed inputs and an initialized register tile; K is logical and never padded.
pub(super) struct Tile<'a, C: PackedComplex> {
    pub(super) left: (*const C::Component, *const C::Component),
    pub(super) right: (*const C::Component, *const C::Component),
    pub(super) strides: (usize, usize),
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) count: usize,
    pub(super) sums: &'a mut [C; ROWS * COLUMNS],
}

/// # Safety
/// The split panels cover `block`, and this invocation exclusively owns its output slots.
unsafe fn micro_tiles<C: PackedComplex, const ISA: u8>(
    work: &super::Work<'_>,
    (left, right): (&Panel<C::Component>, &Panel<C::Component>),
    block: Block,
) {
    let lanes = lane_count(ISA, size_of::<C>());
    for column in (0..block.columns).step_by(lanes) {
        for row in (0..block.rows).step_by(ROWS) {
            let rows = (block.rows - row).min(ROWS);
            let columns = (block.columns - column).min(lanes);
            let mut sums = [C::ZERO; ROWS * COLUMNS];

            for local_row in 0..rows {
                let offset = ((block.batch * work.axes.rows + block.row + row + local_row)
                    * work.axes.n)
                    + block.column
                    + column;
                for local_column in 0..columns {
                    if block.load {
                        // SAFETY: the preceding K block initialized this job's output.
                        sums[local_row * COLUMNS + local_column] = unsafe {
                            work.output
                                .cast::<C>()
                                .add(offset + local_column)
                                .read_unaligned()
                        };
                    }
                }
            }

            // SAFETY: row/column select initialized starts in each split plane.
            let tile = unsafe {
                Tile {
                    left: (left.real.add(row), left.imaginary.add(row)),
                    right: (right.real.add(column), right.imaginary.add(column)),
                    strides: (left.stride, right.stride),
                    rows,
                    columns,
                    count: block.count,
                    sums: &mut sums,
                }
            };
            // SAFETY: supports established ISA/FMA eligibility; tile's ranges are proven above.
            unsafe { update::<C, ISA>(tile) };

            for local_row in 0..rows {
                let offset = ((block.batch * work.axes.rows + block.row + row + local_row)
                    * work.axes.n)
                    + block.column
                    + column;
                for local_column in 0..columns {
                    // SAFETY: job owns the complete output column block, including these tails.
                    unsafe {
                        work.output
                            .cast::<C>()
                            .add(offset + local_column)
                            .write_unaligned(sums[local_row * COLUMNS + local_column])
                    };
                }
            }
        }
    }
}

/// # Safety
/// Tile spans are initialized and exclusive; nonzero ISA additionally requires its host features.
unsafe fn update<C: PackedComplex, const ISA: u8>(tile: Tile<'_, C>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if ISA != 0 && tile.columns == lane_count(ISA, size_of::<C>()) {
        // SAFETY: full-width logical columns and supports-proven FMA plus SSE2 or AVX2.
        unsafe { C::vector::<ISA>(tile) };
        return;
    }

    for inner in 0..tile.count {
        for row in 0..tile.rows {
            for column in 0..tile.columns {
                // SAFETY: all accesses are logical coordinates inside the initialized split panels.
                unsafe {
                    let left = C::join(
                        tile.left.0.add(inner * tile.strides.0 + row).read(),
                        tile.left.1.add(inner * tile.strides.0 + row).read(),
                    );
                    let right = C::join(
                        tile.right.0.add(inner * tile.strides.1 + column).read(),
                        tile.right.1.add(inner * tile.strides.1 + column).read(),
                    );
                    let index = row * COLUMNS + column;
                    tile.sums[index] = tile.sums[index].accumulate(left, right);
                }
            }
        }
    }
}
