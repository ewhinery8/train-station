//! Scalar-splat, row-broadcast, and contiguous-inner drivers.
//!
//! The hot loop is generic over [`LaneOps`] and `#[inline(always)]` so each
//! `#[target_feature]` wrapper compiles it with that ISA. Tails are the same
//! body at one lane, called out of line, and never load or store past the
//! logical span.

use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::SpanPlan;

pub(crate) struct LiveDispatch<'a> {
    pub isa: Option<Isa>,
    pub plan: &'a SpanPlan,
}

/// One-lane register of `L`'s element type, for scalar tails.
type Scalar<L> = <<L as LaneOps>::Elem as LaneElement>::Scalar;

struct Piece<'a, B> {
    body: B,
    job: &'a LiveJob<'a>,
    row: &'a RowPos,
}

struct At<'a> {
    plan: &'a SpanPlan,
    row: &'a RowPos,
    op: usize,
    col: usize,
}

pub(crate) struct LiveJob<'a> {
    pub plan: &'a SpanPlan,
    pub inputs: [*const u8; 2],
    pub output: *mut u8,
    pub start: usize,
    pub end: usize,
}

struct RowPos {
    inline: [usize; INLINE_RANK],
    heap: Vec<usize>,
    bytes: [isize; 3],
}

impl RowPos {
    fn seek(plan: &SpanPlan, row: usize) -> Self {
        let spilled = plan.outer_len() > INLINE_RANK;
        let mut pos = Self {
            inline: [0; INLINE_RANK],
            heap: if spilled {
                vec![0; plan.outer_len()]
            } else {
                Vec::new()
            },
            bytes: [0; 3],
        };

        let mut rest = row;
        for axis in (0..plan.outer_len()).rev() {
            let dim = plan.outer_size(axis).max(1);
            pos.set(axis, rest % dim);
            rest /= dim;
        }

        pos.rebias(plan);
        pos
    }

    fn advance(&mut self, plan: &SpanPlan) {
        for axis in (0..plan.outer_len()).rev() {
            let dim = plan.outer_size(axis).max(1);
            let coord = self.get(axis);
            if coord + 1 < dim {
                self.set(axis, coord + 1);
                for op in 0..3 {
                    self.bytes[op] = self.bytes[op].wrapping_add(plan.outer_stride(axis, op));
                }
                return;
            }

            let scale = -coord_delta(coord);
            for op in 0..3 {
                let step = plan.outer_stride(axis, op).wrapping_mul(scale);
                self.bytes[op] = self.bytes[op].wrapping_add(step);
            }
            self.set(axis, 0);
        }
    }

    fn rebias(&mut self, plan: &SpanPlan) {
        self.bytes = [0; 3];
        for axis in 0..plan.outer_len() {
            let coord = self.get(axis);
            if coord != 0 {
                let scale = coord_delta(coord);
                for op in 0..3 {
                    let step = plan.outer_stride(axis, op).wrapping_mul(scale);
                    self.bytes[op] = self.bytes[op].wrapping_add(step);
                }
            }
        }
    }

    fn get(&self, axis: usize) -> usize {
        if self.heap.is_empty() {
            self.inline[axis]
        } else {
            self.heap[axis]
        }
    }

    fn set(&mut self, axis: usize, coord: usize) {
        if self.heap.is_empty() {
            self.inline[axis] = coord;
        } else {
            self.heap[axis] = coord;
        }
    }
}

/// # Safety
/// `job` pointers are live for `[start, end)` logical outputs. Inner strides are
/// 0 or the element width in bytes. Each active lane is an initialized input and an exclusive output.
/// Signed outer displacements are relative to each layout's byte offset, never
/// to a worker's range start. Seeking a partial row and carrying to the next row
/// therefore use the same validated coordinates as a full serial traversal.
#[inline(always)]
// SAFETY: the live cursor addresses initialized inputs and an exclusive output.
pub(crate) unsafe fn drive_binary<B: BinaryBody, L: LaneOps>(body: B, job: &LiveJob<'_>) {
    if job.start >= job.end {
        return;
    }

    debug_assert!(job.plan.numel == 0 || job.end <= job.plan.numel);
    let inner = job.plan.inner.max(1);
    let mut index = job.start;
    let mut col = index % inner;
    let mut row = RowPos::seek(job.plan, index / inner);

    while index < job.end {
        let count = (inner - col).min(job.end - index);
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
        unsafe {
            binary_segment::<B, L>(
                Piece {
                    body,
                    job,
                    row: &row,
                },
                (col, count),
            )
        };

        index += count;
        if index >= job.end {
            break;
        }

        row.advance(job.plan);
        col = 0;
    }
}

/// # Safety
/// Same as [`drive_binary`] for one input.
#[inline(always)]
// SAFETY: the live cursor addresses initialized inputs and an exclusive output.
pub(crate) unsafe fn drive_unary<B: UnaryBody, L: LaneOps>(body: B, job: &LiveJob<'_>) {
    if job.start >= job.end {
        return;
    }

    debug_assert!(job.plan.numel == 0 || job.end <= job.plan.numel);
    let inner = job.plan.inner.max(1);
    let mut index = job.start;
    let mut col = index % inner;
    let mut row = RowPos::seek(job.plan, index / inner);

    while index < job.end {
        let count = (inner - col).min(job.end - index);
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
        unsafe {
            unary_segment::<B, L>(
                Piece {
                    body,
                    job,
                    row: &row,
                },
                (col, count),
            )
        };

        index += count;
        if index >= job.end {
            break;
        }

        row.advance(job.plan);
        col = 0;
    }
}

/// # Safety
/// `piece.row` and `place = (column, count)` select a segment of the job's row; the live cursor
/// addresses initialized inputs and an exclusive output for those `count` elements.
#[inline(always)]
unsafe fn binary_segment<B: BinaryBody, L: LaneOps>(piece: Piece<'_, B>, place: (usize, usize)) {
    let Piece { body, job, row } = piece;
    let (col, count) = place;
    let left_splat = job.plan.inner_stride[0] == 0;
    let right_splat = job.plan.inner_stride[1] == 0;
    match (left_splat, right_splat) {
        (true, true) => {
            // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
            unsafe { binary_kind::<B, L, true, true>(Piece { body, job, row }, (col, count)) }
        }
        (true, false) => {
            // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
            unsafe { binary_kind::<B, L, true, false>(Piece { body, job, row }, (col, count)) }
        }
        (false, true) => {
            // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
            unsafe { binary_kind::<B, L, false, true>(Piece { body, job, row }, (col, count)) }
        }
        (false, false) => {
            // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
            unsafe { binary_kind::<B, L, false, false>(Piece { body, job, row }, (col, count)) }
        }
    }
}

/// # Safety
/// `piece.row` and `place = (column, count)` select a segment of the job's row; the live cursor
/// addresses initialized inputs and an exclusive output for those `count` elements.
#[inline(always)]
unsafe fn binary_kind<B: BinaryBody, L: LaneOps, const LEFT: bool, const RIGHT: bool>(
    piece: Piece<'_, B>,
    place: (usize, usize),
) {
    let Piece { body, job, row } = piece;
    let (col, count) = place;

    let left = operand(
        job.inputs[0],
        At {
            plan: job.plan,
            row,
            op: 0,
            col,
        },
    );
    let right = operand(
        job.inputs[1],
        At {
            plan: job.plan,
            row,
            op: 1,
            col,
        },
    );
    let out = operand_out(
        job.output,
        At {
            plan: job.plan,
            row,
            op: 2,
            col,
        },
    );

    let wide = count / L::WIDTH * L::WIDTH;
    let mut done = 0;
    while done < wide {
        // SAFETY: `done + WIDTH` stays inside this logical segment.
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output for the active lanes.
        unsafe { binary_vector::<B, L, LEFT, RIGHT>(body, (left, right, out), done) };
        done += L::WIDTH;
    }

    while done < count {
        // SAFETY: `done` is one logical element of this segment, initialized in both inputs and
        // exclusive in the output.
        unsafe { binary_scalar::<B, Scalar<L>, LEFT, RIGHT>(body, left, right, out, done) };
        done += 1;
    }
}

/// # Safety
/// `ptrs` address initialized inputs and an exclusive output for the element or vector at index
/// `done`, inside the contiguous inner segment.
#[inline(always)]
unsafe fn binary_vector<B: BinaryBody, L: LaneOps, const LEFT: bool, const RIGHT: bool>(
    body: B,
    ptrs: (*const L::Elem, *const L::Elem, *mut L::Elem),
    done: usize,
) {
    let (left, right, out) = ptrs;
    // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
    let lhs = unsafe { load_known::<L, LEFT>(left, done) };
    // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
    let rhs = unsafe { load_known::<L, RIGHT>(right, done) };
    // SAFETY: the live cursor addresses initialized inputs and an exclusive output for the active lanes.
    unsafe { L::store(L::run_binary(body, lhs, rhs), out.add(done)) };
}

/// One remainder element at index `done` through `body`, on the one-lane register `S`.
///
/// Out of line: a remainder is shorter than one register, and an inlined body there makes LLVM's
/// loop vectorizer vectorize and interleave every remainder loop, which dominated compile time.
/// `S` is the one-lane register itself, so the drivers of every ISA share one instantiation.
///
/// # Safety
/// `left` addresses one initialized element when `LEFT` is set, otherwise `left.add(done)`
/// addresses `S::WIDTH` of them; the same holds for `right` and `RIGHT`. `out.add(done)`
/// addresses `S::WIDTH` exclusive element slots.
#[inline(never)]
#[allow(clippy::too_many_arguments)] // Three pointers as one tuple would pass through memory.
pub(in crate::ops::shared) unsafe fn binary_scalar<
    B: BinaryBody,
    S: LaneOps,
    const LEFT: bool,
    const RIGHT: bool,
>(
    body: B,
    left: *const S::Elem,
    right: *const S::Elem,
    out: *mut S::Elem,
    done: usize,
) {
    // SAFETY: the caller proved the left element, repeated or at `done`.
    let lhs = unsafe { load_known::<S, LEFT>(left, done) };
    // SAFETY: the caller proved the right element, repeated or at `done`.
    let rhs = unsafe { load_known::<S, RIGHT>(right, done) };
    // SAFETY: the caller proved the exclusive output slot at `done`.
    unsafe { S::run_binary(body, lhs, rhs).store(out.add(done)) };
}

/// # Safety
/// `piece.row` and `place = (column, count)` select a segment of the job's row; the live cursor
/// addresses initialized inputs and an exclusive output for those `count` elements.
#[inline(always)]
unsafe fn unary_segment<B: UnaryBody, L: LaneOps>(piece: Piece<'_, B>, place: (usize, usize)) {
    let Piece { body, job, row } = piece;
    let splat = job.plan.inner_stride[0] == 0;
    if splat {
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output for the active lanes.
        unsafe { unary_kind::<B, L, true>(Piece { body, job, row }, place) }
    } else {
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output for the active lanes.
        unsafe { unary_kind::<B, L, false>(Piece { body, job, row }, place) }
    }
}

/// # Safety
/// `piece.row` and `place = (column, count)` select a segment of the job's row; the live cursor
/// addresses initialized inputs and an exclusive output for those `count` elements.
#[inline(always)]
unsafe fn unary_kind<B: UnaryBody, L: LaneOps, const SPLAT: bool>(
    piece: Piece<'_, B>,
    place: (usize, usize),
) {
    let Piece { body, job, row } = piece;
    let (col, count) = place;

    let input = operand(
        job.inputs[0],
        At {
            plan: job.plan,
            row,
            op: 0,
            col,
        },
    );
    let out = operand_out(
        job.output,
        At {
            plan: job.plan,
            row,
            op: 1,
            col,
        },
    );

    let wide = count / L::WIDTH * L::WIDTH;
    let mut done = 0;
    while done < wide {
        // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
        unsafe { unary_vector::<B, L, SPLAT>(body, (input, out), done) };
        done += L::WIDTH;
    }

    while done < count {
        // SAFETY: `done` is one logical element of this segment, initialized in the input and
        // exclusive in the output.
        unsafe { unary_scalar::<B, Scalar<L>, SPLAT>(body, (input, out), done) };
        done += 1;
    }
}

/// # Safety
/// `ptrs` address initialized inputs and an exclusive output for the element or vector at index
/// `done`, inside the contiguous inner segment.
#[inline(always)]
unsafe fn unary_vector<B: UnaryBody, L: LaneOps, const SPLAT: bool>(
    body: B,
    ptrs: (*const L::Elem, *mut L::Elem),
    done: usize,
) {
    let (input, out) = ptrs;
    // SAFETY: the live cursor addresses initialized inputs and an exclusive output.
    let value_in = unsafe { load_known::<L, SPLAT>(input, done) };
    // SAFETY: the live cursor addresses initialized inputs and an exclusive output for the active lanes.
    unsafe { L::store(L::run_unary(body, value_in), out.add(done)) };
}

/// One remainder element at index `done` through `body`, on the one-lane register `S`. Out of
/// line and generic over `S` for the reasons given on [`binary_scalar`].
///
/// # Safety
/// `ptrs` is `(input, out)`. `input` addresses one initialized element when `SPLAT` is set,
/// otherwise `input.add(done)` addresses `S::WIDTH` of them. `out.add(done)` addresses `S::WIDTH`
/// exclusive element slots.
#[inline(never)]
pub(in crate::ops::shared) unsafe fn unary_scalar<B: UnaryBody, S: LaneOps, const SPLAT: bool>(
    body: B,
    ptrs: (*const S::Elem, *mut S::Elem),
    done: usize,
) {
    let (input, out) = ptrs;
    // SAFETY: the caller proved the input element, repeated or at `done`.
    let value_in = unsafe { load_known::<S, SPLAT>(input, done) };
    // SAFETY: the caller proved the exclusive output slot at `done`.
    unsafe { S::run_unary(body, value_in).store(out.add(done)) };
}

/// # Safety
/// `ptr` addresses an initialized element when `SPLAT` is set; otherwise `ptr.add(done)` addresses
/// `L::WIDTH` initialized elements inside the contiguous inner segment.
#[inline(always)]
unsafe fn load_known<L: LaneOps, const SPLAT: bool>(ptr: *const L::Elem, done: usize) -> L {
    if SPLAT {
        // SAFETY: the repeated element is an initialized value of the element type.
        unsafe { L::splat(ptr.read()) }
    } else {
        // SAFETY: `done` is inside the contiguous inner segment.
        unsafe { L::load(ptr.add(done)) }
    }
}

fn operand<T>(base: *const u8, at: At<'_>) -> *const T {
    let At { plan, row, op, col } = at;
    let mut byte = plan.base[op].wrapping_add_signed(row.bytes[op]);
    if plan.inner_stride[op] != 0 {
        byte = byte.wrapping_add_signed(plan.inner_stride[op].wrapping_mul(col as isize));
    }

    base.wrapping_add(byte).cast()
}

fn operand_out<T>(base: *mut u8, at: At<'_>) -> *mut T {
    let At { plan, row, op, col } = at;
    let mut byte = plan.base[op].wrapping_add_signed(row.bytes[op]);
    if plan.inner_stride[op] != 0 {
        byte = byte.wrapping_add_signed(plan.inner_stride[op].wrapping_mul(col as isize));
    }

    base.wrapping_add(byte).cast()
}

fn coord_delta(coord: usize) -> isize {
    coord as isize
}
