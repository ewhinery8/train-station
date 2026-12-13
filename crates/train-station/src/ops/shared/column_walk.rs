//! The column walk behind every tensor-indexed write: `gather` and
//! `index_select` adjoints, `scatter`, `scatter_add` and their adjoints.
//!
//! A write is `target[.., index[..], ..] <- source[..]` along one axis `dim`. A
//! column is one position of the iteration shape with `dim` removed. Two
//! columns never address the same target slot, so ranks take contiguous column
//! ranges, and each rank visits a column's entries in ascending order of `dim`.
//! A slot therefore receives its writes in one fixed order for every worker
//! count: `scatter` keeps the last logical writer, `scatter_add` adds in
//! ascending order, and the bytes do not depend on the team.
//!
//! [`Combine`] says what one write does: add an `f32`, store a copy of the
//! element, or store `+0`.

use std::marker::PhantomData;

use super::INLINE_RANK;
use super::index_lines::{
    Channels, FirstFailure, Segments, index_error, nonempty_shape, out_of_range, read_index,
};
use super::packed_line::write_packed_line;
use super::small::Small;
use crate::dtype::Element;
use crate::error::{ErrorKind, TensorError};
use crate::ops::gather::index;

/// What one indexed write does to its target slot.
pub(crate) trait Combine {
    /// The element type; the accesses are unaligned, so any byte address is valid.
    type Item: Copy;
    /// Bytes of one element.
    const WIDTH: usize = size_of::<Self::Item>();
    /// Whether a store to a slot far from the cache gains from fetching the line early.
    /// A write that reads its slot first already has the load in flight.
    const PREFETCH: bool = false;

    /// Writes the combination of `*source` into `*slot`.
    ///
    /// # Safety
    ///
    /// `source` addresses one initialized element (or is ignored by the
    /// implementation) and `slot` one exclusively owned element.
    unsafe fn store(source: *const Self::Item, slot: *mut Self::Item);

    /// [`Self::store`] on byte addresses.
    ///
    /// # Safety
    ///
    /// As [`Self::store`].
    #[inline(always)]
    unsafe fn one(source: *const u8, slot: *mut u8) {
        // SAFETY: forwarded from the caller.
        unsafe { Self::store(source.cast(), slot.cast()) }
    }

    /// [`Self::store`] for `len` consecutive elements on both sides.
    ///
    /// # Safety
    ///
    /// As [`Self::store`] for each element; the two ranges do not overlap.
    #[inline(always)]
    unsafe fn row(source: *const u8, row: *mut u8, len: usize) {
        let (source, row) = (source.cast::<Self::Item>(), row.cast::<Self::Item>());
        for lane in 0..len {
            // SAFETY: forwarded from the caller.
            unsafe { Self::store(source.add(lane), row.add(lane)) };
        }
    }
}

/// `slot += source` on `f32`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct AddF32;

impl Combine for AddF32 {
    type Item = f32;

    /// # Safety
    /// As the trait declaration: `source` and `slot` address elements valid for this combine.
    #[inline(always)]
    unsafe fn store(source: *const f32, slot: *mut f32) {
        // SAFETY: forwarded from the caller; unaligned accesses are valid on any byte address.
        unsafe { slot.write_unaligned(slot.read_unaligned() + source.read_unaligned()) }
    }
}

/// `slot = source` on a `T`-wide element.
pub(crate) struct Assign<T>(PhantomData<T>);

impl<T: Copy> Combine for Assign<T> {
    type Item = T;
    const PREFETCH: bool = true;

    /// # Safety
    /// As the trait declaration: `source` and `slot` address elements valid for this combine.
    #[inline(always)]
    unsafe fn store(source: *const T, slot: *mut T) {
        // SAFETY: forwarded from the caller.
        unsafe { slot.write_unaligned(source.read_unaligned()) }
    }

    /// # Safety
    /// As the trait declaration: the two byte ranges of `len` elements are valid and do not
    /// overlap.
    #[inline(always)]
    unsafe fn row(source: *const u8, row: *mut u8, len: usize) {
        // SAFETY: forwarded from the caller; the ranges do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(source, row, len * size_of::<T>()) }
    }
}

/// `slot = +0.0` on `f32`; the source is never read.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ZeroF32;

impl Combine for ZeroF32 {
    type Item = f32;

    /// # Safety
    /// As the trait declaration: `source` and `slot` address elements valid for this combine.
    #[inline(always)]
    unsafe fn store(_source: *const f32, slot: *mut f32) {
        // SAFETY: forwarded from the caller.
        unsafe { slot.write_unaligned(0.0) }
    }

    /// # Safety
    /// As the trait declaration: the two byte ranges of `len` elements are valid and do not
    /// overlap.
    #[inline(always)]
    unsafe fn row(_source: *const u8, row: *mut u8, len: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { std::ptr::write_bytes(row, 0, len * size_of::<f32>()) }
    }
}

/// The geometry of one indexed write. Channel order is index, source, target.
///
/// `shape` is the iteration shape (the index's, with a rank-0 index counted as
/// one axis of extent 1), `strides` hold each channel's byte stride per
/// iteration axis (the index and source strides at the index's positions, the
/// target's own strides), and `bases` each channel's byte offset at position 0.
/// `bound` is the target's extent along `dim`.
pub(crate) struct ColumnShape<'a> {
    pub operation: &'static str,
    pub dim: usize,
    pub bound: usize,
    pub shape: &'a [usize],
    pub strides: [&'a [isize]; 3],
    pub bases: [isize; 3],
}

/// The operands of a write and where its first failure is recorded.
pub(crate) struct ColumnJob<'a> {
    pub pointers: ColumnPointers,
    pub first: &'a FirstFailure,
}

/// A stretch of consecutive columns of one row: first offsets, per-column steps and count.
struct ColumnRun {
    offsets: [isize; 3],
    steps: [isize; 3],
    first_column: usize,
    len: usize,
}

/// Column-ordered view of a write: the shape and strides without `dim`, and
/// the strides along it.
pub(crate) struct Columns {
    pub(crate) operation: &'static str,
    pub(crate) dim: usize,
    pub(crate) line: usize,
    pub(crate) bound: usize,
    pub(crate) columns: usize,
    reduced_shape: Small<usize, INLINE_RANK>,
    reduced: [Small<isize, INLINE_RANK>; 3],
    pub(crate) line_steps: [isize; 3],
    bases: [isize; 3],
}

#[derive(Clone, Copy)]
pub(crate) struct ColumnPointers {
    pub index: *const u8,
    pub source: *const u8,
    pub target: *mut u8,
}

// SAFETY: the launch joins before the leases drop. Ranks read the index and
// source and write disjoint target columns.
unsafe impl Send for ColumnPointers {}
// SAFETY: as above.
unsafe impl Sync for ColumnPointers {}

fn without_axis<T: Copy + Default>(values: &[T], dim: usize) -> Small<T, INLINE_RANK> {
    let mut reduced = Small::filled(values.len() - 1, T::default());
    let slots = reduced.as_mut_slice();
    slots[..dim].copy_from_slice(&values[..dim]);
    slots[dim..].copy_from_slice(&values[dim + 1..]);
    reduced
}

impl Columns {
    pub(crate) fn new(geometry: &ColumnShape<'_>) -> Self {
        let dim = geometry.dim;
        let reduced_shape = without_axis(geometry.shape, dim);

        Self {
            operation: geometry.operation,
            dim,
            line: geometry.shape[dim],
            bound: geometry.bound,
            columns: reduced_shape.as_slice().iter().product(),
            reduced_shape,
            reduced: geometry.strides.map(|axes| without_axis(axes, dim)),
            line_steps: geometry.strides.map(|axes| axes[dim]),
            bases: geometry.bases,
        }
    }

    pub(crate) fn walk(&self, start: usize) -> Segments<'_, 3> {
        Segments::at(
            Channels {
                shape: self.reduced_shape.as_slice(),
                strides: [
                    self.reduced[0].as_slice(),
                    self.reduced[1].as_slice(),
                    self.reduced[2].as_slice(),
                ],
                bases: self.bases,
            },
            start,
        )
    }

    /// Writes the columns `range`, noting the lowest failing `column * line + entry`.
    ///
    /// A run of columns is a stretch of one row of the last reduced axis. When
    /// that axis is the denser one in the source, the run is written entry by
    /// entry so each pass streams a contiguous stretch; otherwise column by
    /// column. Both orders write every slot's entries in ascending order.
    ///
    /// # Safety
    ///
    /// `range` lies inside the columns. Every index, source and target offset
    /// the strides produce addresses an initialized element of its operand
    /// (type `I` for the index),
    /// with target offsets valid for every index value below the axis bound.
    /// `target` is exclusively owned for these columns.
    pub(crate) unsafe fn write<M: Combine, I: Element + Into<i64>>(
        &self,
        job: &ColumnJob<'_>,
        range: (usize, usize),
    ) {
        let mut walk = self.walk(range.0);
        let steps = walk.steps();
        let denser_along_columns = steps[1].unsigned_abs() < self.line_steps[1].unsigned_abs();
        let mut column = range.0;

        while column < range.1 {
            if job.first.stops(column * self.line) {
                return;
            }

            let run = walk.next(range.1 - column);
            // A lone column has nothing to stream across: its line is the run.
            let entry_major = denser_along_columns && run.len > 1;
            let run_at = ColumnRun {
                offsets: run.offsets,
                steps,
                first_column: column,
                len: run.len,
            };

            // SAFETY: forwarded from the caller.
            let clean = unsafe {
                if entry_major {
                    self.write_entry_major::<M, I>(job, &run_at)
                } else {
                    self.write_column_major::<M, I>(job, &run_at)
                }
            };

            if !clean {
                return;
            }

            column += run.len;
        }
    }

    /// # Safety
    /// As [`Self::write`] for the columns of `run`. Returns whether no index failed.
    unsafe fn write_column_major<M: Combine, I: Element + Into<i64>>(
        &self,
        job: &ColumnJob<'_>,
        run: &ColumnRun,
    ) -> bool {
        let ColumnPointers {
            index,
            source,
            target,
        } = job.pointers;
        let [index_line, source_line, target_line] = self.line_steps;
        let (line, bound) = (self.line, self.bound);
        let [mut index_at, mut source_at, mut target_at] = run.offsets;

        if index_line == size_of::<I>() as isize
            && source_line == M::WIDTH as isize
            && target_line == M::WIDTH as isize
        {
            // Every operand's line is packed: the common last-axis write.
            for member in 0..run.len {
                // SAFETY: forwarded from the caller; a packed line is `line` adjacent elements.
                let failed = unsafe {
                    write_packed_line::<M, I>(
                        (index.offset(index_at), source.offset(source_at)),
                        target.offset(target_at),
                        (line, bound),
                    )
                };
                if let Some(entry) = failed {
                    job.first.note((run.first_column + member) * line + entry);
                    return false;
                }

                index_at += run.steps[0];
                source_at += run.steps[1];
                target_at += run.steps[2];
            }

            return true;
        }

        for member in 0..run.len {
            let key = (run.first_column + member) * line;
            let (mut index_entry, mut source_entry) = (index_at, source_at);
            for entry in 0..line {
                // SAFETY: forwarded from the caller.
                let value = unsafe { index::read::<I>(index, index_entry) };
                if out_of_range(value, bound) {
                    job.first.note(key + entry);
                    return false;
                }

                // SAFETY: `value` is in `0..bound`; this column owns its slots.
                unsafe {
                    M::one(
                        source.offset(source_entry),
                        target.offset(target_at + value as isize * target_line),
                    );
                }

                index_entry += index_line;
                source_entry += source_line;
            }

            index_at += run.steps[0];
            source_at += run.steps[1];
            target_at += run.steps[2];
        }

        true
    }

    /// # Safety
    /// As [`Self::write`] for the columns of `run`. Returns whether no index failed.
    /// A failure does not stop the pass: a lower key can still follow in it.
    ///
    /// When the index does not move between the columns of the run (a vector
    /// index of `index_select`), each entry reads and checks its index once and
    /// the run is one row write; unit steps on both sides make that a vector op.
    unsafe fn write_entry_major<M: Combine, I: Element + Into<i64>>(
        &self,
        job: &ColumnJob<'_>,
        run: &ColumnRun,
    ) -> bool {
        let ColumnPointers {
            index,
            source,
            target,
        } = job.pointers;
        let [index_line, source_line, target_line] = self.line_steps;
        let (line, bound) = (self.line, self.bound);
        let [index_base, source_base, target_base] = run.offsets;
        let [index_step, source_step, target_step] = run.steps;
        let unit = M::WIDTH as isize;
        let mut clean = true;

        for entry in 0..line {
            let index_at = index_base + entry as isize * index_line;
            let source_at = source_base + entry as isize * source_line;

            if index_step == 0 {
                // SAFETY: forwarded from the caller.
                let value = unsafe { index::read::<I>(index, index_at) };
                if out_of_range(value, bound) {
                    job.first.note(run.first_column * line + entry);
                    clean = false;
                    continue;
                }

                // SAFETY: `value` is in `0..bound`; the columns of this run own their slots.
                unsafe {
                    let row = target.offset(target_base + value as isize * target_line);
                    if source_step == unit && target_step == unit {
                        M::row(source.offset(source_at), row, run.len);
                    } else {
                        for member in 0..run.len {
                            M::one(
                                source.offset(source_at + member as isize * source_step),
                                row.offset(member as isize * target_step),
                            );
                        }
                    }
                }

                continue;
            }

            for member in 0..run.len {
                let key = (run.first_column + member) * line + entry;
                // SAFETY: forwarded from the caller.
                let value =
                    unsafe { index::read::<I>(index, index_at + member as isize * index_step) };
                if out_of_range(value, bound) {
                    job.first.note(key);
                    clean = false;
                    continue;
                }

                // SAFETY: `value` is in `0..bound`; this column owns its slots.
                unsafe {
                    M::one(
                        source.offset(source_at + member as isize * source_step),
                        target.offset(
                            target_base
                                + member as isize * target_step
                                + value as isize * target_line,
                        ),
                    );
                }
            }
        }

        clean
    }

    /// The error for the column-major key `key` recorded by the I64 write.
    ///
    /// # Safety
    /// `key` was recorded by [`Self::write`] with I64 indices over the same operands.
    pub(crate) unsafe fn failure(&self, index: *const u8, key: usize) -> TensorError {
        let (column, entry) = (key / self.line, key % self.line);
        let mut walk = Segments::<1>::at(
            Channels {
                shape: self.reduced_shape.as_slice(),
                strides: [self.reduced[0].as_slice()],
                bases: [self.bases[0]],
            },
            column,
        );

        let offset = walk.next(1).offsets[0] + entry as isize * self.line_steps[0];
        // SAFETY: the recorded key addressed an initialized index element.
        let value = unsafe { read_index(index, offset) };

        index_error(self.operation, value, (self.dim, self.bound))
    }
}

/// The index tensor of a write: base pointer, iteration shape, byte strides and offset.
#[derive(Clone, Copy)]
pub(crate) struct IndexView<'a> {
    pub base: *const u8,
    pub shape: &'a [usize],
    pub strides: &'a [isize],
    pub offset: isize,
}

/// The error for the lowest *row-major* position of the index outside `0..bound`.
///
/// Ranks find failures in column order; the position a user can name is the
/// first one in row-major order, so the failure path rescans the index serially.
/// The message names the value, so every worker count reports the same text.
///
/// # Safety
///
/// `view` addresses initialized index elements of type `I` for every position of its shape.
pub(crate) unsafe fn lowest_failure<I: Element + Into<i64>>(
    operation: &str,
    axis: (usize, usize),
    view: IndexView<'_>,
) -> TensorError {
    let bound = axis.1;
    let shape = nonempty_shape(view.shape);
    let total: usize = shape.iter().product();

    let mut walk = Segments::<1>::at(
        Channels {
            shape,
            strides: [view.strides],
            bases: [view.offset],
        },
        0,
    );
    let [step] = walk.steps();
    let mut left = total;

    while left > 0 {
        let run = walk.next(left);
        left -= run.len;
        let mut at = run.offsets[0];
        for _ in 0..run.len {
            // SAFETY: forwarded from the caller.
            let value = unsafe { index::read::<I>(view.base, at) };
            if out_of_range(value, bound) {
                return index_error(operation, value, axis);
            }
            at += step;
        }
    }

    TensorError::new(
        ErrorKind::Execution,
        format!("{operation}(): an index changed while it was being applied"),
    )
}
