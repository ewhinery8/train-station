//! The source-gradient sweep of `scatter` and `scatter_add`: one rank walks its
//! columns and writes the cotangent each source element receives.

use std::sync::atomic::{AtomicBool, Ordering};

use super::adjoint::Routing;
use crate::dtype::Element;
use crate::ops::gather::index;
use crate::ops::shared::column_walk::Columns;
use crate::ops::shared::index_lines::{FirstFailure, out_of_range};

#[derive(Clone, Copy)]
pub(in crate::ops::shared) struct SourcePointers {
    pub index: *const u8,
    pub cotangent: *const u8,
    pub output: *mut u8,
}

// SAFETY: the launch joins before the leases drop; ranks read the index and
// cotangent and write the disjoint output columns they own.
unsafe impl Send for SourcePointers {}
// SAFETY: as above.
unsafe impl Sync for SourcePointers {}

/// What a rank of the source-gradient pass needs besides its columns.
pub(in crate::ops::shared) struct Sweep<'a> {
    pub pointers: SourcePointers,
    pub routing: Routing,
    pub first: &'a FirstFailure,
    pub starved: &'a AtomicBool,
}

/// Writes the output entries of columns `range`.
///
/// # Safety
///
/// `range` lies inside the columns. The index, cotangent and output offsets the
/// strides produce address initialized elements (type `I` for the index and cotangent offsets for every
/// index value below the bound), and the output is exclusively owned for these
/// columns.
pub(in crate::ops::shared) unsafe fn sweep<I: Element + Into<i64>>(
    columns: &Columns,
    plan: Sweep<'_>,
    range: (usize, usize),
) {
    let Sweep {
        pointers,
        routing,
        first,
        starved,
    } = plan;

    let mut claims = Vec::new();
    if routing == Routing::Last {
        if claims.try_reserve_exact(columns.bound).is_err() {
            starved.store(true, Ordering::Relaxed);
            return;
        }
        claims.resize(columns.bound, u32::MAX);
    }

    let mut walk = columns.walk(range.0);
    let steps = walk.steps();
    let mut tag = 0u32;
    let mut column = range.0;

    while column < range.1 {
        if first.stops(column * columns.line) {
            return;
        }

        let run = walk.next(range.1 - column);

        for member in 0..run.len {
            let at =
                [0, 1, 2].map(|channel| run.offsets[channel] + member as isize * steps[channel]);
            let key = (column + member) * columns.line;

            // SAFETY: forwarded from the caller.
            let clean = unsafe {
                match routing {
                    Routing::Last => {
                        if tag == u32::MAX {
                            claims.fill(u32::MAX);
                            tag = 0;
                        }
                        let clean = sweep_last::<I>(columns, pointers, (at, &mut claims, tag));
                        tag += 1;
                        clean
                    }
                    Routing::All => sweep_all::<I>(columns, pointers, at),
                }
            };

            if !clean {
                first.note(key);
                return;
            }
        }

        column += run.len;
    }
}

/// One column, entries descending: the first claim of a destination is its last
/// writer and takes the cotangent, every other write of it gets `+0`.
///
/// # Safety
/// As [`sweep`] for the column at the byte offsets `at` (index, cotangent, output).
unsafe fn sweep_last<I: Element + Into<i64>>(
    columns: &Columns,
    pointers: SourcePointers,
    column: ([isize; 3], &mut [u32], u32),
) -> bool {
    let ([index_at, cotangent_at, output_at], claims, tag) = column;
    let [index_line, cotangent_line, output_line] = columns.line_steps;

    for entry in (0..columns.line).rev() {
        // SAFETY: forwarded from the caller.
        let value =
            unsafe { index::read::<I>(pointers.index, index_at + entry as isize * index_line) };
        if out_of_range(value, columns.bound) {
            return false;
        }

        let slot = value as usize;
        // SAFETY: `value` is in `0..bound`, the claim table's length.
        let claimed = unsafe { claims.get_unchecked_mut(slot) };

        let kept = if *claimed == tag {
            0.0
        } else {
            *claimed = tag;
            // SAFETY: forwarded from the caller.
            unsafe {
                pointers
                    .cotangent
                    .offset(cotangent_at + value as isize * cotangent_line)
                    .cast::<f32>()
                    .read_unaligned()
            }
        };

        // SAFETY: forwarded from the caller; this column owns the entry.
        unsafe {
            pointers
                .output
                .offset(output_at + entry as isize * output_line)
                .cast::<f32>()
                .write_unaligned(kept);
        }
    }

    true
}

/// One column, entries ascending: every entry takes the cotangent of its destination.
///
/// # Safety
/// As [`sweep_last`].
unsafe fn sweep_all<I: Element + Into<i64>>(
    columns: &Columns,
    pointers: SourcePointers,
    at: [isize; 3],
) -> bool {
    let [index_at, cotangent_at, output_at] = at;
    let [index_line, cotangent_line, output_line] = columns.line_steps;

    for entry in 0..columns.line {
        // SAFETY: forwarded from the caller.
        let value =
            unsafe { index::read::<I>(pointers.index, index_at + entry as isize * index_line) };

        if out_of_range(value, columns.bound) {
            return false;
        }

        // SAFETY: forwarded from the caller; this column owns the entry.
        unsafe {
            let taken = pointers
                .cotangent
                .offset(cotangent_at + value as isize * cotangent_line)
                .cast::<f32>()
                .read_unaligned();
            pointers
                .output
                .offset(output_at + entry as isize * output_line)
                .cast::<f32>()
                .write_unaligned(taken);
        }
    }

    true
}
