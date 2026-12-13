//! Odometer walk over an index region, advancing byte offsets incrementally.
//!
//! The region is the set of positions a basic index selects. The map from the
//! region to the indexed tensor is injective, so every parent offset is
//! visited at most once. One side of the walk is the indexed tensor (`parent`);
//! the other is a tensor aligned with the region dimensions (`other`).

use crate::ops::shared::INLINE_RANK;

use crate::ops::index::plan::Axis;
use crate::ops::index::region_tiles::{
    RegionCopy, RegionGrid, RegionLane, StridedCopy, copy_grid, copy_strided,
};
use crate::ops::shared::small::Small;

const STEP_INLINE: usize = 2 * INLINE_RANK;

/// One walked dimension: its coordinate count and the byte step per coordinate.
#[derive(Clone, Copy)]
struct Step {
    length: usize,
    parent: isize,
    other: isize,
}

/// One innermost run: `length` elements starting at the two byte offsets.
pub(in crate::ops::index) struct Run {
    pub parent: isize,
    pub other: isize,
    pub length: usize,
    pub parent_step: isize,
    pub other_step: isize,
}

/// Region walk with length-1 dimensions dropped and compatible neighbors merged.
pub(in crate::ops::index) struct Walk {
    steps: Small<Step, STEP_INLINE>,
    count: usize,
    parent_start: isize,
    other_start: isize,
}

impl Walk {
    /// Plan the walk of a nonempty region.
    ///
    /// `parent` holds the byte strides of the indexed tensor. `other` holds the
    /// byte stride of the second tensor for each region dimension (0 where it
    /// broadcasts) and the byte offset of its first element.
    pub(in crate::ops::index) fn new(
        axes: &[Axis],
        parent: &[isize],
        other: (&[isize], isize),
    ) -> Self {
        let (other_strides, other_start) = other;
        let mut steps = Small::filled(
            axes.len(),
            Step {
                length: 1,
                parent: 0,
                other: 0,
            },
        );

        let mut count = 0usize;
        let mut parent_start = 0isize;
        let mut region = 0usize;

        for axis in axes {
            match *axis {
                Axis::Pick { parent: dim, index } => {
                    parent_start += index as isize * parent[dim];
                }
                Axis::Slice {
                    parent: dim,
                    start,
                    step,
                    length,
                } => {
                    parent_start += start as isize * parent[dim];
                    if length > 1 {
                        count = push_merged(
                            steps.as_mut_slice(),
                            count,
                            Step {
                                length,
                                parent: parent[dim] * step as isize,
                                other: other_strides[region],
                            },
                        );
                    }
                    region += 1;
                }
                Axis::Inserted => region += 1,
            }
        }

        Self {
            steps,
            count,
            parent_start,
            other_start,
        }
    }

    /// Plan a walk that touches only the indexed tensor.
    pub(in crate::ops::index) fn parent_only(axes: &[Axis], parent: &[isize]) -> Self {
        let none =
            Small::<isize, INLINE_RANK>::filled(crate::ops::index::plan::region_rank(axes), 0);
        Self::new(axes, parent, (none.as_slice(), 0))
    }

    /// Calls `run` once per innermost run, in logical (row-major region) order.
    pub(in crate::ops::index) fn for_each_run(&self, mut run: impl FnMut(&Run)) {
        let steps = &self.steps.as_slice()[..self.count];
        let Some((inner, outer)) = steps.split_last() else {
            run(&Run {
                parent: self.parent_start,
                other: self.other_start,
                length: 1,
                parent_step: 0,
                other_step: 0,
            });
            return;
        };

        let mut counters = Small::<usize, STEP_INLINE>::filled(outer.len(), 0);
        let counters = counters.as_mut_slice();
        let (mut parent, mut other) = (self.parent_start, self.other_start);

        loop {
            run(&Run {
                parent,
                other,
                length: inner.length,
                parent_step: inner.parent,
                other_step: inner.other,
            });

            let mut axis = outer.len();
            loop {
                if axis == 0 {
                    return;
                }
                axis -= 1;
                let step = outer[axis];
                counters[axis] += 1;
                parent += step.parent;
                other += step.other;

                if counters[axis] < step.length {
                    break;
                }

                parent -= step.parent * step.length as isize;
                other -= step.other * step.length as isize;
                counters[axis] = 0;
            }
        }
    }

    /// Last two axes form a register transpose: source rows are contiguous and
    /// destination columns are contiguous, with at least a 4×4 rectangle.
    #[inline]
    fn uses_transpose_tiles<const WIDTH: usize>(&self) -> bool {
        let steps = &self.steps.as_slice()[..self.count];
        let Some((columns, rest)) = steps.split_last() else {
            return false;
        };
        let Some(rows) = rest.last() else {
            return false;
        };

        rows.length >= 4
            && columns.length >= 4
            && rows.other == WIDTH as isize
            && columns.parent == WIDTH as isize
            && rows.parent > 0
            && columns.other != WIDTH as isize
    }

    /// One grid per coordinate of the axes outside the last two.
    fn for_each_grid(&self, mut visit: impl FnMut(RegionGrid)) {
        debug_assert!(self.count >= 2);
        let steps = &self.steps.as_slice()[..self.count];
        let columns = &steps[self.count - 1];
        let rows = &steps[self.count - 2];
        let leading = &steps[..self.count - 2];

        let mut counters = Small::<usize, STEP_INLINE>::filled(leading.len(), 0);
        let counters = counters.as_mut_slice();
        let (mut parent, mut other) = (self.parent_start, self.other_start);

        loop {
            visit(RegionGrid {
                parent,
                other,
                rows: rows.length,
                columns: columns.length,
                row_parent: rows.parent,
                row_other: rows.other,
                column_parent: columns.parent,
                column_other: columns.other,
            });

            let mut axis = leading.len();
            loop {
                if axis == 0 {
                    return;
                }
                axis -= 1;
                let step = leading[axis];
                counters[axis] += 1;
                parent += step.parent;
                other += step.other;

                if counters[axis] < step.length {
                    break;
                }

                parent -= step.parent * step.length as isize;
                other -= step.other * step.length as isize;
                counters[axis] = 0;
            }
        }
    }
}

/// Append `step`, folding it into the previous (outer) step when one linear
/// stride walks both: `outer = inner * inner.length` on both sides.
fn push_merged(steps: &mut [Step], count: usize, step: Step) -> usize {
    if let Some(outer) = count.checked_sub(1).map(|last| &mut steps[last])
        && step.parent.checked_mul(step.length as isize) == Some(outer.parent)
        && step.other.checked_mul(step.length as isize) == Some(outer.other)
    {
        outer.length *= step.length;
        outer.parent = step.parent;
        outer.other = step.other;
        return count;
    }

    steps[count] = step;
    count + 1
}

/// Copy `other` into `parent` for every region element, `width` bytes each.
///
/// # Safety
///
/// Every offset the walk produces addresses `width` bytes inside the allocation
/// behind `to` (exclusively owned) and behind `from` (initialized there). The
/// two allocations do not overlap. `copy.width` is 1, 2, 4, 8 or 16. `copy.lane`
/// is scalar, or SSE2/AVX2 is enabled on this host.
pub(in crate::ops::index) unsafe fn copy_region(
    walk: &Walk,
    bases: (*mut u8, *const u8),
    copy: RegionCopy,
) {
    let RegionCopy { width, lane } = copy;
    // SAFETY: forwarded from the caller.
    unsafe {
        match width {
            1 => copy_runs::<1>(walk, bases, lane),
            2 => copy_runs::<2>(walk, bases, lane),
            4 => copy_runs::<4>(walk, bases, lane),
            8 => copy_runs::<8>(walk, bases, lane),
            16 => copy_runs::<16>(walk, bases, lane),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// Store `width` zero bytes at every region position of `parent`.
///
/// # Safety
///
/// Every `parent` offset the walk produces addresses `width` bytes inside the
/// allocation behind `to`, which is exclusively owned. `width` is 1, 2, 4, 8 or 16.
pub(in crate::ops::index) unsafe fn zero_region(width: usize, walk: &Walk, to: *mut u8) {
    // SAFETY: forwarded from the caller.
    unsafe {
        match width {
            1 => zero_runs::<1>(walk, to),
            2 => zero_runs::<2>(walk, to),
            4 => zero_runs::<4>(walk, to),
            8 => zero_runs::<8>(walk, to),
            16 => zero_runs::<16>(walk, to),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// # Safety
/// As [`copy_region`] for `WIDTH`.
unsafe fn copy_runs<const WIDTH: usize>(
    walk: &Walk,
    bases: (*mut u8, *const u8),
    lane: RegionLane,
) {
    if lane != RegionLane::Scalar && walk.uses_transpose_tiles::<WIDTH>() {
        walk.for_each_grid(|grid| {
            // SAFETY: each grid is a sub-rectangle of the forwarded region.
            unsafe { copy_grid::<WIDTH>(&grid, bases, lane) };
        });
        return;
    }

    let (to, from) = bases;
    let width = WIDTH as isize;

    walk.for_each_run(|run| {
        let destination = to.wrapping_offset(run.parent);
        let source = from.wrapping_offset(run.other);

        // SAFETY: the caller proved every run offset in span.
        unsafe {
            if run.parent_step == width && run.other_step == width {
                destination.copy_from_nonoverlapping(source, run.length * WIDTH);
                return;
            }

            copy_strided::<WIDTH>(
                &StridedCopy {
                    destination,
                    source,
                    length: run.length,
                    destination_step: run.parent_step,
                    source_step: run.other_step,
                },
                lane,
            );
        }
    });
}

/// # Safety
/// As [`zero_region`] for `WIDTH`.
unsafe fn zero_runs<const WIDTH: usize>(walk: &Walk, to: *mut u8) {
    let width = WIDTH as isize;

    walk.for_each_run(|run| {
        let mut destination = to.wrapping_offset(run.parent);

        // SAFETY: the caller proved every run offset in span.
        unsafe {
            if run.parent_step == width {
                destination.write_bytes(0, run.length * WIDTH);
                return;
            }

            for _ in 0..run.length {
                destination.write_bytes(0, WIDTH);
                destination = destination.wrapping_offset(run.parent_step);
            }
        }
    });
}
