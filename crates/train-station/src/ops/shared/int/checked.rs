//! Row loops of a body that can reject a pair (a zero divisor, `MIN / -1`).
//!
//! A row runs in chunks. Every pair of a chunk is computed with a neutral operand where the
//! pair is rejected, so nothing traps, and the rejections are ORed into one flag without a
//! branch per element. Only a flagged chunk is rescanned, serially, for its first rejected
//! position, and that position is the one recorded: the lowest over all ranks, whatever the
//! worker count, the vector width or the tail. A rank stops at its first failure, or earlier
//! when a lower rank already failed. A failing call publishes nothing, so the output a chunk
//! wrote before it was flagged is never visible.

use super::engine::{IntBody, IntElement, Row};
use crate::ops::shared::index_lines::FirstFailure;

/// Elements per chunk: a flagged chunk costs at most one more pass of this size.
const CHUNK: usize = 4096;

/// One row of a fallible body: the body, the row length and where the row starts.
struct Run<'a, B> {
    body: B,
    len: usize,
    base: usize,
    failure: &'a FirstFailure,
}

/// Runs one row of a fallible body, which starts at flat position `place.0`.
///
/// # Safety
/// As [`super::engine::run_range`] for the row.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn checked_row<T: IntElement, B: IntBody>(
    body: B,
    row: Row,
    place: (usize, &FirstFailure),
) {
    let width = size_of::<T>() as isize;
    let output_width = size_of::<B::Output<T>>() as isize;

    let Row {
        left,
        right,
        output,
        steps,
        len,
    } = row;

    let run = Run {
        body,
        len,
        base: place.0,
        failure: place.1,
    };

    if steps[2] == output_width {
        let (left, right) = (left.cast::<T>(), right.cast::<T>());
        let out = output.cast::<B::Output<T>>();
        // SAFETY: the caller's row addresses `len` output slots; `i < len`.
        let store = |i: usize, value: B::Output<T>| unsafe { out.add(i).write_unaligned(value) };

        if steps[0] == width && steps[1] == width {
            // SAFETY: both inputs hold `len` elements; `i < len`.
            let load =
                |i: usize| unsafe { (left.add(i).read_unaligned(), right.add(i).read_unaligned()) };
            chunks::<T, B>(run, load, store);
            return;
        }
        if steps[0] == 0 && steps[1] == width {
            // SAFETY: the left input holds at least one element.
            let held = unsafe { left.read_unaligned() };
            // SAFETY: the right input holds `len` elements; `i < len`.
            let load = |i: usize| unsafe { (held, right.add(i).read_unaligned()) };
            chunks::<T, B>(run, load, store);
            return;
        }
        if steps[0] == width && steps[1] == 0 {
            // SAFETY: the right input holds at least one element.
            let held = unsafe { right.read_unaligned() };
            // SAFETY: the left input holds `len` elements; `i < len`.
            let load = |i: usize| unsafe { (left.add(i).read_unaligned(), held) };
            chunks::<T, B>(run, load, store);
            return;
        }
    }

    let at = |base: *const u8, step: isize, i: usize| base.wrapping_offset(step * i as isize);
    // SAFETY: element `i < len` has its two input addresses inside the call's spans.
    let load = |i: usize| unsafe {
        (
            at(left, steps[0], i).cast::<T>().read_unaligned(),
            at(right, steps[1], i).cast::<T>().read_unaligned(),
        )
    };

    // SAFETY: element `i < len` has its output address inside the call's span.
    let store = |i: usize, value: B::Output<T>| unsafe {
        output
            .wrapping_offset(steps[2] * i as isize)
            .cast::<B::Output<T>>()
            .write_unaligned(value)
    };

    chunks::<T, B>(run, load, store);
}

#[inline(always)]
fn chunks<T: IntElement, B: IntBody>(
    run: Run<'_, B>,
    load: impl Fn(usize) -> (T, T),
    store: impl Fn(usize, B::Output<T>),
) {
    let Run {
        body,
        len,
        base,
        failure,
    } = run;

    let mut done = 0;
    while done < len {
        if failure.stops(base + done) {
            return;
        }
        let end = len.min(done + CHUNK);
        let mut rejected = false;
        for i in done..end {
            let (left, right) = load(i);
            let (value, bad) = body.apply_checked(left, right);
            rejected |= bad;
            store(i, value);
        }

        if rejected {
            for i in done..end {
                let (left, right) = load(i);
                if body.apply_checked(left, right).1 {
                    failure.note(base + i);
                    return;
                }
            }
        }

        done = end;
    }
}
