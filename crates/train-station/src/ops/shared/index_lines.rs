//! Shared parts of the tensor-indexed operations: gather, index_select and the
//! boolean-mask pair.
//!
//! - [`FirstFailure`]: the lowest failing position across a team, so the error
//!   does not depend on the worker count.
//! - [`read_index`], [`out_of_range`], [`index_error`]: typed I64 index access
//!   and the one `ErrorKind::Index` message every path reports.
//! - [`missing_gradient`], [`first_cotangent`], [`saved_input`]: the one
//!   `ErrorKind::Gradient` text every indexing derivative reports for a
//!   cotangent or saved input it did not receive.
//! - [`Segments`]: a row-major walk over a flat range that advances several
//!   byte-offset channels incrementally and unravels the start once.
//! - [`copy_configurations`]: the team schedules of a data-movement kernel.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{SavedOrigin, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, LiveSpan, cap_workers,
    elementwise_candidates, signature_access,
};
pub(crate) use crate::operation::shape::fits_target;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::drivers::launch::note_fail;
use crate::ops::shared::small::Small;
use crate::tensor::Tensor;

/// Rank-0 tensors index as one axis of extent 1, as in ATen's `ensure_nonempty_*`.
#[inline]
pub(crate) fn nonempty_shape(shape: &[usize]) -> &[usize] {
    if shape.is_empty() { &[1] } else { shape }
}

/// Byte strides matching [`nonempty_shape`]. The single axis has extent 1, so its stride is unused.
#[inline]
pub(crate) fn nonempty_strides(strides: &[isize]) -> &[isize] {
    if strides.is_empty() { &[0] } else { strides }
}

/// The gradient error `"<operation> <tail>"` for a value a derivative needed and did not receive.
pub(crate) fn missing_gradient(operation: &str, tail: &str) -> TensorError {
    TensorError::new(ErrorKind::Gradient, format!("{operation} {tail}"))
}

/// The first cotangent of `operation`, or `"<operation> cotangent is missing"`.
pub(crate) fn first_cotangent<'a>(
    operation: &str,
    cotangents: &'a [Tensor],
) -> Result<&'a Tensor, TensorError> {
    cotangents
        .first()
        .ok_or_else(|| missing_gradient(operation, "cotangent is missing"))
}

/// The saved value of input `ordinal`, or `"<operation> <tail>"` when none was saved.
pub(crate) fn saved_input<'a>(
    saved: &'a [SavedValue],
    operation: &str,
    (ordinal, tail): (usize, &str),
) -> Result<&'a SavedValue, TensorError> {
    saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::input(ordinal))
        .ok_or_else(|| missing_gradient(operation, tail))
}

/// The lowest failing position any rank reported.
///
/// A rank scans its range in ascending order and stops once an earlier or equal
/// failure is recorded, so the minimum is the first failing position of the
/// whole range for any worker count.
pub(crate) struct FirstFailure(AtomicUsize);

impl FirstFailure {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self(AtomicUsize::new(usize::MAX))
    }

    /// Whether a failure at or before `position` is already recorded.
    #[inline]
    pub(crate) fn stops(&self, position: usize) -> bool {
        self.0.load(Ordering::Relaxed) <= position
    }

    #[inline]
    pub(crate) fn note(&self, position: usize) {
        note_fail(&self.0, position);
    }

    /// The first failing position, after every rank has joined.
    #[inline]
    pub(crate) fn get(&self) -> Option<usize> {
        match self.0.load(Ordering::Relaxed) {
            usize::MAX => None,
            position => Some(position),
        }
    }
}

/// Reads one I64 index.
///
/// # Safety
///
/// `base.offset(offset)` addresses eight initialized bytes of an I64 element.
#[inline(always)]
pub(crate) unsafe fn read_index(base: *const u8, offset: isize) -> i64 {
    // SAFETY: forwarded from the caller.
    unsafe { base.offset(offset).cast::<i64>().read_unaligned() }
}

/// Whether `value` is outside `0..size`. A negative value wraps to a huge `u64`.
#[inline(always)]
pub(crate) const fn out_of_range(value: i64, size: usize) -> bool {
    (value as u64) >= size as u64
}

/// The one error for an index outside its axis. It names the value, not the
/// position, so every team size reports the same text.
pub(crate) fn index_error(operation: &str, value: i64, axis: (usize, usize)) -> TensorError {
    let (dim, size) = axis;
    TensorError::new(
        ErrorKind::Index,
        format!(
            "{operation}(): index {value} is out of bounds for dimension {dim} with size {size}"
        ),
    )
}

/// One run of a row-major walk: byte offsets of its first element and its length.
pub(crate) struct Run<const N: usize> {
    pub offsets: [isize; N],
    pub len: usize,
}

/// Row-major walk over `shape` from a flat start, with `N` byte-offset channels.
///
/// Each run lies inside one row of the last axis and advances every channel by
/// that axis' stride per element. Start unravel costs one division per axis;
/// every later row is one incremental carry.
pub(crate) struct Segments<'a, const N: usize> {
    row_len: usize,
    column: usize,
    steps: [isize; N],
    outer: &'a [usize],
    outer_strides: [&'a [isize]; N],
    coords: Small<usize, INLINE_RANK>,
    rows: [isize; N],
}

/// The geometry of a [`Segments`] walk: a nonempty shape (rank 0 is one
/// element), each channel's byte stride per axis (empty at rank 0) and each
/// channel's byte offset at position 0.
#[derive(Clone, Copy)]
pub(crate) struct Channels<'a, const N: usize> {
    pub shape: &'a [usize],
    pub strides: [&'a [isize]; N],
    pub bases: [isize; N],
}

impl<'a, const N: usize> Segments<'a, N> {
    /// Starts at flat position `start` of the channels' shape.
    pub(crate) fn at(channels: Channels<'a, N>, start: usize) -> Self {
        let Channels {
            shape,
            strides,
            bases,
        } = channels;

        let (row_len, outer) = match shape.split_last() {
            Some((&last, outer)) => (last, outer),
            None => (1, &[][..]),
        };

        let mut steps = [0isize; N];
        let mut outer_strides: [&[isize]; N] = [&[]; N];
        for channel in 0..N {
            steps[channel] = strides[channel].last().copied().unwrap_or(0);
            outer_strides[channel] = &strides[channel][..outer.len().min(strides[channel].len())];
        }

        let mut coords = Small::filled(outer.len(), 0usize);
        let mut rows = bases;
        let mut rest = start / row_len;
        for axis in (0..outer.len()).rev() {
            let coordinate = rest % outer[axis];
            rest /= outer[axis];
            coords.as_mut_slice()[axis] = coordinate;
            for channel in 0..N {
                rows[channel] += coordinate as isize * outer_strides[channel][axis];
            }
        }

        Self {
            row_len,
            column: start % row_len,
            steps,
            outer,
            outer_strides,
            coords,
            rows,
        }
    }

    /// The byte stride of the last axis for each channel.
    #[inline]
    pub(crate) fn steps(&self) -> [isize; N] {
        self.steps
    }

    /// The next run: the rest of the current row, at most `limit` elements.
    #[inline]
    pub(crate) fn next(&mut self, limit: usize) -> Run<N> {
        let len = (self.row_len - self.column).min(limit);
        let mut offsets = self.rows;
        for (offset, step) in offsets.iter_mut().zip(self.steps) {
            *offset += self.column as isize * step;
        }

        self.column += len;
        if self.column == self.row_len {
            self.column = 0;
            self.carry();
        }

        Run { offsets, len }
    }

    fn carry(&mut self) {
        let coords = self.coords.as_mut_slice();
        for axis in (0..self.outer.len()).rev() {
            coords[axis] += 1;
            for channel in 0..N {
                self.rows[channel] += self.outer_strides[channel][axis];
            }

            if coords[axis] < self.outer[axis] {
                return;
            }

            for (row, strides) in self.rows.iter_mut().zip(self.outer_strides) {
                *row -= strides[axis] * self.outer[axis] as isize;
            }
            coords[axis] = 0;
        }
    }
}

/// Team schedules of a data-movement kernel: serial plus the 2 and 4 worker
/// teams the issued traffic pays for, never more workers than `work_units`.
///
/// The names are the shared scalar-cleanup schedules, so forced schedules and
/// the invariance catalog address these kernels like the elementwise ones.
pub(crate) fn copy_configurations(
    query: ConfigurationQuery<'_>,
    work_units: usize,
) -> ConfigurationSet {
    let traffic = signature_access(query.signature());
    traffic_configurations(query, work_units, traffic)
}

/// [`copy_configurations`] for a kernel that reads only the elements it
/// selects: `gather` and `index_select`.
///
/// An operand's whole extent is not traffic here. A pick of 64 rows from a
/// table of 50000 reads those rows, and a pick of a million elements from a
/// table of a thousand reads that table once and finds the rest in cache. The
/// moved bytes are the output written, each source element read at most once
/// (at most the output's size) and `index_reads` I64 reads; the cache
/// footprint is the same set of bytes.
pub(crate) fn selection_configurations(
    query: ConfigurationQuery<'_>,
    index_reads: usize,
) -> ConfigurationSet {
    let signature = query.signature();
    let output = signature.outputs.first().map(|spec| spec.layout);
    let width = output.map_or(4, |layout| layout.element_stride().max(1)) as u64;
    let output_bytes = output.map_or(0, |layout| layout.numel() as u64) * width;
    let source_bytes = signature
        .inputs
        .first()
        .map_or(0, |spec| spec.layout.numel() as u64 * width);
    let moved = output_bytes
        .saturating_add(source_bytes.min(output_bytes))
        .saturating_add(index_reads as u64 * 8);

    traffic_configurations(query, index_reads, (moved, moved, moved))
}

/// Candidates for `traffic` as `(logical, cache, issued)` bytes.
fn traffic_configurations(
    query: ConfigurationQuery<'_>,
    work_units: usize,
    traffic: (u64, u64, u64),
) -> ConfigurationSet {
    let (logical_bytes, cache_bytes, issued_bytes) = traffic;
    let signature = query.signature();
    let output = signature.outputs.first().map(|spec| spec.layout);

    elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: output.map_or(0, |layout| layout.numel()),
        worker_limit: cap_workers(query).min(work_units.clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 1,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: output.map_or(4, |layout| layout.element_stride().clamp(1, 255) as u16),
        proposal: query.proposal(),
    })
}
