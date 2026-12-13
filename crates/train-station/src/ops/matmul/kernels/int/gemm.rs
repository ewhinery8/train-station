//! Blocked scalar integer GEMM.
//!
//! Each output element accumulates `wrapping_mul` products in ascending K, then one
//! wrapping bias add. Tile order does not change those bits: the K loop of one element
//! is still `0..K`. Empty K writes zeros (plus bias when linear fused one) and does not
//! read the contraction operands. No vector lane: `int_vector::contraction_lane_vectorizes`
//! stays false until a paired measurement shows a gain.
//! Forced teams own disjoint batch/column blocks through the admitted CPU grant.

use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::{Offsets, StridedAxes, advance_offsets};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::engine::IntElement;

use crate::ops::matmul::kernels::gemm::Gemm;
use crate::ops::matmul::kernels::{gemm, gemm::setup::Prefix};

pub(in crate::ops::matmul) const ROW_TILE: usize = 8;
pub(in crate::ops::matmul) const K_TILE: usize = 32;
const ACCUMULATORS: usize = ROW_TILE * ROW_TILE;

pub(in crate::ops::matmul) fn contract(
    call: &mut KernelCall<'_>,
    gemm: Gemm,
) -> Result<(), TensorError> {
    let lane = IntLane::of(call.inputs()[0].spec().dtype).expect("integer contraction dtype");
    debug_assert_ne!(call.inputs()[0].spec().dtype.name, "bool");

    match lane {
        IntLane::U8 => walk::<u8>(call, &gemm),
        IntLane::I8 => walk::<i8>(call, &gemm),
        IntLane::U16 => walk::<u16>(call, &gemm),
        IntLane::I16 => walk::<i16>(call, &gemm),
        IntLane::U32 => walk::<u32>(call, &gemm),
        IntLane::I32 => walk::<i32>(call, &gemm),
        IntLane::U64 => walk::<u64>(call, &gemm),
        IntLane::I64 => walk::<i64>(call, &gemm),
        IntLane::U128 => walk::<u128>(call, &gemm),
        IntLane::I128 => walk::<i128>(call, &gemm),
    }
}

fn walk<T: IntElement>(call: &mut KernelCall<'_>, gemm: &Gemm) -> Result<(), TensorError> {
    let rank = gemm.batch_rank;
    let out_layout = call.outputs()[0].spec().layout;
    let shape = &out_layout.shape()[..rank];
    let mut inline_left = [0isize; INLINE_RANK];
    let mut inline_right = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_left, mut heap_right, mut heap_coords);

    let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
        (
            &mut inline_left[..rank],
            &mut inline_right[..rank],
            &mut inline_coords[..rank],
        )
    } else {
        heap_left = vec![0; rank];
        heap_right = vec![0; rank];
        heap_coords = vec![0; rank];
        (
            &mut heap_left[..],
            &mut heap_right[..],
            &mut heap_coords[..],
        )
    };

    gemm::setup::fill_prefix(
        Prefix {
            layout: call.inputs()[0].spec().layout,
            prefix_len: gemm.left_prefix,
        },
        left_strides,
        shape,
    );
    gemm::setup::fill_prefix(
        Prefix {
            layout: call.inputs()[1].spec().layout,
            prefix_len: gemm.right_prefix,
        },
        right_strides,
        shape,
    );

    let batch_count = if rank == 0 {
        1
    } else {
        shape.iter().copied().product()
    };
    let mut bases = Offsets {
        left: gemm.left_off,
        right: gemm.right_off,
        out: gemm.out_off,
    };
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers() as usize);

    if workers > 1 {
        return run_team::<T>(
            call,
            gemm,
            BatchAxes {
                shape,
                left_strides,
                right_strides,
                out_strides: &out_layout.byte_strides()[..rank],
            },
        );
    }

    for index in 0..batch_count {
        blocked::<T>(gemm, bases, (0, gemm.n));
        if index + 1 == batch_count {
            break;
        }
        advance_offsets(
            &mut bases,
            &mut StridedAxes {
                shape,
                left_strides,
                right_strides,
                out_strides: &out_layout.byte_strides()[..rank],
                coords,
            },
        );
    }

    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct BatchAxes<'a> {
    shape: &'a [usize],
    left_strides: &'a [isize],
    right_strides: &'a [isize],
    out_strides: &'a [isize],
}

fn run_team<T: IntElement>(
    call: &KernelCall<'_>,
    gemm: &Gemm,
    axes: BatchAxes<'_>,
) -> Result<(), TensorError> {
    let workers = call
        .configuration()
        .expect("integer team configuration")
        .workers() as usize;
    let column_blocks = gemm.n.div_ceil(ROW_TILE);
    let jobs = axes.shape.iter().product::<usize>() * column_blocks;

    call.run_ranked(workers, |worker| {
        let (start, end) = crate::ops::matmul::kernels::cpu::partition_tiles(jobs, worker, workers);

        for job in start..end {
            let batch = job / column_blocks;
            let column = job % column_blocks * ROW_TILE;

            let bases = Offsets {
                left: gemm::setup::offset_at(gemm.left_off, batch, (axes.shape, axes.left_strides)),
                right: gemm::setup::offset_at(
                    gemm.right_off,
                    batch,
                    (axes.shape, axes.right_strides),
                ),
                out: gemm::setup::offset_at(gemm.out_off, batch, (axes.shape, axes.out_strides)),
            };

            blocked::<T>(gemm, bases, (column, (column + ROW_TILE).min(gemm.n)));
        }
    })
}

fn blocked<T: IntElement>(gemm: &Gemm, bases: Offsets, columns: (usize, usize)) {
    let mut row0 = 0usize;
    while row0 < gemm.rows {
        let rows = (gemm.rows - row0).min(ROW_TILE);
        let mut col0 = columns.0;
        while col0 < columns.1 {
            let cols = (columns.1 - col0).min(ROW_TILE);
            let mut acc = [T::ZERO; ACCUMULATORS];
            let mut k0 = 0usize;
            while k0 < gemm.k {
                let ks = (gemm.k - k0).min(K_TILE);
                accumulate::<T>(
                    gemm,
                    &mut Tile {
                        bases,
                        origin: (row0, col0, k0),
                        size: (rows, cols, ks),
                        acc: &mut acc,
                    },
                );
                k0 += ks;
            }

            store::<T>(
                gemm,
                Stored {
                    out_base: bases.out,
                    origin: (row0, col0),
                    size: (rows, cols),
                    acc: &acc,
                },
            );

            col0 += ROW_TILE;
        }
        row0 += ROW_TILE;
    }
}

struct Tile<'a, T: IntElement> {
    bases: Offsets,
    origin: (usize, usize, usize),
    size: (usize, usize, usize),
    acc: &'a mut [T; ACCUMULATORS],
}

fn accumulate<T: IntElement>(gemm: &Gemm, tile: &mut Tile<'_, T>) {
    let Tile {
        bases,
        origin,
        size,
        acc,
    } = tile;
    let (row0, col0, k0) = *origin;
    let (rows, cols, ks) = *size;
    let left = gemm.left.wrapping_add(bases.left);
    let right = gemm.right.wrapping_add(bases.right);

    for local_row in 0..rows {
        for local_k in 0..ks {
            let k = k0 + local_k;
            let factor = load::<T>(
                left,
                element_offset((row0 + local_row, gemm.left_row), (k, gemm.left_k)),
            );
            for local_col in 0..cols {
                let other = load::<T>(
                    right,
                    element_offset((k, gemm.right_k), (col0 + local_col, gemm.right_n)),
                );

                let slot = &mut acc[local_row * ROW_TILE + local_col];
                *slot = slot.wrapping_add(factor.wrapping_mul(other));
            }
        }
    }
}

struct Stored<'a, T: IntElement> {
    out_base: usize,
    origin: (usize, usize),
    size: (usize, usize),
    acc: &'a [T; ACCUMULATORS],
}

fn store<T: IntElement>(gemm: &Gemm, stored: Stored<'_, T>) {
    let Stored {
        out_base,
        origin,
        size,
        acc,
    } = stored;
    let (row0, col0) = origin;
    let (rows, cols) = size;
    let out = gemm.out.wrapping_add(out_base);

    for local_row in 0..rows {
        for local_col in 0..cols {
            let mut value = acc[local_row * ROW_TILE + local_col];
            if !gemm.bias.is_null() {
                let column = col0 + local_col;
                let bias_at = gemm
                    .bias_off
                    .wrapping_add_signed((column as isize).wrapping_mul(gemm.bias_stride));
                value = value.wrapping_add(load::<T>(gemm.bias, bias_at));
            }

            let offset = element_offset(
                (row0 + local_row, gemm.out_row),
                (col0 + local_col, gemm.out_n),
            );
            store_at::<T>(out, offset, value);
        }
    }
}

#[inline]
fn element_offset(row: (usize, isize), column: (usize, isize)) -> usize {
    let (row, row_stride) = row;
    let (column, column_stride) = column;
    0usize
        .wrapping_add_signed((row as isize).wrapping_mul(row_stride))
        .wrapping_add_signed((column as isize).wrapping_mul(column_stride))
}

#[inline(always)]
fn load<T: IntElement>(base: *const u8, offset: usize) -> T {
    // SAFETY: the caller places `offset` on an initialized element of `T`.
    unsafe { base.wrapping_add(offset).cast::<T>().read() }
}

#[inline(always)]
fn store_at<T: IntElement>(base: *mut u8, offset: usize, value: T) {
    // SAFETY: the caller places `offset` on an exclusive destination element.
    unsafe { base.wrapping_add(offset).cast::<T>().write(value) }
}
