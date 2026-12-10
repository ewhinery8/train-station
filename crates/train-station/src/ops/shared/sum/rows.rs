//! Canonical sums of contiguous rows: one loop over rows of any length, nothing per row but
//! the row's own loads and adds.
//!
//! The tree is the one [`canonical`](crate::ops::shared::canonical) defines: element `i` of
//! a block adds into lane `i mod W`, lanes fold by halves, blocks combine through the binary
//! counter.
//! Two identities keep it in registers:
//!
//! - A lane's first add is `+0.0 + x`. Adding the raw `x` instead changes a result only
//!   where it is an exact zero, and only in its sign, so one `+ 0.0` on the row total
//!   restores every bit (`settle`).
//! - A lane that received no element holds `+0.0`. Adding it changes nothing but that same
//!   sign, so registers past a short row's length are never loaded.

use crate::ops::shared::canonical::{CanonicalFloat, STACK, finish, push};
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::fold::{FoldLanes, TreeElement, fold_registers};

/// Rows of `count` adjacent elements whose starts are `step` elements apart.
#[derive(Clone, Copy)]
pub(crate) struct RowSpan<E> {
    pub source: *const E,
    pub step: usize,
    pub count: usize,
    pub rows: usize,
}

/// Rows published per pass of the mean divide, so the totals are still in L1.
const SCALE_ROWS: usize = 256;

/// Writes the canonical sum of every row of `span` to `out`, or its mean.
///
/// # Safety
/// The caller's target features include `L`'s. Every row of `span` is `count` initialized
/// elements, and `out` is `span.rows` exclusive elements. `R * L::WIDTH` is the tree's lane
/// count.
#[inline(always)]
pub(crate) unsafe fn reduce_rows<L: FoldLanes, const R: usize>(
    span: &RowSpan<L::Elem>,
    out: *mut L::Elem,
    mean: bool,
) where
    L::Elem: TreeElement,
{
    const { assert!(R * L::WIDTH == <L::Elem as TreeElement>::LANES) };
    let mut done = 0;

    while done < span.rows {
        let rows = SCALE_ROWS.min(span.rows - done);
        let part = RowSpan {
            // SAFETY: row `done` is inside the span.
            source: unsafe { span.source.add(done * span.step) },
            rows,
            ..*span
        };
        // SAFETY: `out` covers these rows; the span's rows are initialized.
        unsafe {
            sum_rows::<L, R>(&part, out.add(done));
            if mean {
                scale::<L>(out.add(done), rows, span.count);
            }
        }
        done += rows;
    }
}

/// The sums of one run of rows, by row length class.
///
/// # Safety
/// As for [`reduce_rows`].
#[inline(always)]
unsafe fn sum_rows<L: FoldLanes, const R: usize>(span: &RowSpan<L::Elem>, out: *mut L::Elem)
where
    L::Elem: TreeElement,
{
    let lanes = <L::Elem as TreeElement>::LANES;
    let n = span.count;

    // SAFETY: forwarded contract; each arm reads `n` elements per row.
    unsafe {
        if n <= L::WIDTH {
            register_rows::<L>(span, out);
        } else if n <= lanes {
            leaf_rows::<L, R>(span, out);
        } else if n <= <L::Elem as TreeElement>::BLOCK {
            block_rows::<L, R>(span, out);
        } else {
            long_rows::<L, R>(span, out);
        }
    }
}

/// Rows of at most one register: one load and the in-register fold.
///
/// # Safety
/// As for [`reduce_rows`], with `span.count <= L::WIDTH`.
#[inline(always)]
unsafe fn register_rows<L: FoldLanes>(span: &RowSpan<L::Elem>, out: *mut L::Elem)
where
    L::Elem: TreeElement,
{
    let zero = <L::Elem as CanonicalFloat>::ZERO;
    let n = span.count;
    let mut x = span.source;

    if n == 1 && span.step == 1 {
        // Adjacent one-element rows: each sum is its element settled, a register of rows
        // at a time.
        let bias = L::splat(zero);
        let mut i = 0;
        // SAFETY: `span.rows` initialized elements in, the same count out.
        unsafe {
            while i + L::WIDTH <= span.rows {
                L::load(x.add(i)).add(bias).store(out.add(i));
                i += L::WIDTH;
            }
            while i < span.rows {
                out.add(i).write(x.add(i).read() + zero);
                i += 1;
            }
        }
        return;
    }

    if n == L::WIDTH {
        for i in 0..span.rows {
            // SAFETY: the row is one full register of initialized elements.
            unsafe {
                out.add(i).write(L::load(x).fold() + zero);
                x = x.add(span.step);
            }
        }
        return;
    }

    // The lanes past the row load as `+0.0` and the fold adds them, which settles the sum.
    let mask = <L::Mask as LaneMask>::first_n(n);
    for i in 0..span.rows {
        // SAFETY: the mask covers the row's `n` initialized elements and no other.
        unsafe {
            out.add(i).write(L::load_masked(x, mask).fold());
            x = x.add(span.step);
        }
    }
}

/// Where a run of fewer than `W` elements ends inside the tree's registers.
#[derive(Clone, Copy)]
struct Tail<M> {
    /// Registers the run fills completely.
    full: usize,
    /// Whether one more register holds the run's last elements.
    partial: bool,
    /// The lanes of that register.
    mask: M,
}

impl<M: LaneMask> Tail<M> {
    #[inline(always)]
    fn new(count: usize, width: usize) -> Self {
        Self {
            full: count / width,
            partial: !count.is_multiple_of(width),
            mask: M::first_n(count % width),
        }
    }
}

/// Register `i` of a run that starts at `x`: loaded whole, loaded under the tail mask, or
/// absent (`+0.0`).
///
/// # Safety
/// The run at `x` covers the registers `tail` calls full and the lanes of its mask.
#[inline(always)]
unsafe fn tail_lanes<L: FoldLanes>(x: *const L::Elem, i: usize, tail: Tail<L::Mask>) -> L
where
    L::Elem: TreeElement,
{
    // SAFETY: the caller's run covers the full registers and the masked lanes.
    unsafe {
        if i < tail.full {
            L::load(x.add(i * L::WIDTH))
        } else if i == tail.full && tail.partial {
            L::load_masked(x.add(i * L::WIDTH), tail.mask)
        } else {
            L::splat(<L::Elem as CanonicalFloat>::ZERO)
        }
    }
}

/// The unsettled tree of a block of fewer than `W` elements, one element per lane, when it
/// reaches `P <= 8` registers. Lanes past the block hold `+0.0` in the tree; adding them
/// changes nothing a later `+ 0.0` does not, so only the `P` registers are loaded and folded.
///
/// # Safety
/// The block at `x` is the initialized elements `tail` describes.
#[inline(always)]
unsafe fn leaf<L: FoldLanes, const R: usize, const P: usize>(
    x: *const L::Elem,
    tail: Tail<L::Mask>,
) -> L::Elem
where
    L::Elem: TreeElement,
{
    let mut lanes = [L::splat(<L::Elem as CanonicalFloat>::ZERO); R];
    for (i, lane) in lanes.iter_mut().enumerate().take(P) {
        // SAFETY: forwarded contract.
        *lane = unsafe { tail_lanes::<L>(x, i, tail) };
    }

    let mut width = R / 2;
    while width >= 1 {
        for i in 0..width {
            if i + width < P {
                lanes[i] = lanes[i].add(lanes[i + width]);
            }
        }
        width /= 2;
    }

    lanes[0].fold()
}

/// [`leaf`] for any count of registers.
///
/// # Safety
/// As for [`leaf`].
#[inline(always)]
unsafe fn leaf_any<L: FoldLanes, const R: usize>(x: *const L::Elem, tail: Tail<L::Mask>) -> L::Elem
where
    L::Elem: TreeElement,
{
    let present = (tail.full + usize::from(tail.partial)).min(R);
    let mut lanes = [L::splat(<L::Elem as CanonicalFloat>::ZERO); R];
    for (i, lane) in lanes.iter_mut().enumerate().take(present) {
        // SAFETY: forwarded contract.
        *lane = unsafe { tail_lanes::<L>(x, i, tail) };
    }

    let mut width = R / 2;
    while width >= 1 {
        for i in 0..present.saturating_sub(width).min(width) {
            lanes[i] = lanes[i].add(lanes[i + width]);
        }
        width /= 2;
    }

    lanes[0].fold()
}

/// The unsettled tree of a block of `groups * W` elements plus a tail.
///
/// # Safety
/// The block at `x` is `groups >= 1` groups of `W` initialized elements and the tail.
#[inline(always)]
unsafe fn block<L: FoldLanes, const R: usize>(
    x: *const L::Elem,
    groups: usize,
    tail: Tail<L::Mask>,
) -> L::Elem
where
    L::Elem: TreeElement,
{
    let width = <L::Elem as TreeElement>::LANES;
    let mut lanes = [L::splat(<L::Elem as CanonicalFloat>::ZERO); R];
    // SAFETY: the block holds `groups >= 1` whole groups of `W` initialized elements.
    unsafe {
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = L::load(x.add(i * L::WIDTH));
        }
        for j in 1..groups {
            let y = x.add(j * width);
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane = lane.add(L::load(y.add(i * L::WIDTH)));
            }
        }

        let y = x.add(groups * width);
        for (i, lane) in lanes.iter_mut().enumerate() {
            if i < tail.full || (i == tail.full && tail.partial) {
                *lane = lane.add(tail_lanes::<L>(y, i, tail));
            }
        }
    }

    fold_registers(lanes)
}

/// Rows longer than one register and at most `W` elements.
///
/// # Safety
/// As for [`reduce_rows`], with `L::WIDTH < span.count <= W`.
#[inline(always)]
unsafe fn leaf_rows<L: FoldLanes, const R: usize>(span: &RowSpan<L::Elem>, out: *mut L::Elem)
where
    L::Elem: TreeElement,
{
    let tail = Tail::<L::Mask>::new(span.count, L::WIDTH);

    // SAFETY: forwarded contract; `P` is the count of registers a row reaches.
    unsafe {
        match span.count.div_ceil(L::WIDTH) {
            2 => leaf_loop::<L, R, 2>(span, tail, out),
            3 => leaf_loop::<L, R, 3>(span, tail, out),
            4 => leaf_loop::<L, R, 4>(span, tail, out),
            5 => leaf_loop::<L, R, 5>(span, tail, out),
            6 => leaf_loop::<L, R, 6>(span, tail, out),
            7 => leaf_loop::<L, R, 7>(span, tail, out),
            8 => leaf_loop::<L, R, 8>(span, tail, out),
            // Every register of a tree that fits the machine's sixteen: unrolled.
            registers if registers == R && R <= 16 => leaf_loop::<L, R, R>(span, tail, out),
            _ => leaf_loop::<L, R, 0>(span, tail, out),
        }
    }
}

/// One loop of [`leaf_rows`]: `P` registers a row, or any count when `P` is zero.
///
/// # Safety
/// As for [`leaf_rows`]; `tail` describes one row.
#[inline(always)]
unsafe fn leaf_loop<L: FoldLanes, const R: usize, const P: usize>(
    span: &RowSpan<L::Elem>,
    tail: Tail<L::Mask>,
    out: *mut L::Elem,
) where
    L::Elem: TreeElement,
{
    let zero = <L::Elem as CanonicalFloat>::ZERO;
    let mut x = span.source;

    for i in 0..span.rows {
        // SAFETY: the row is `count` initialized elements, which `tail` describes.
        unsafe {
            let sum = if P == 0 {
                leaf_any::<L, R>(x, tail)
            } else {
                leaf::<L, R, P>(x, tail)
            };
            out.add(i).write(sum + zero);
            x = x.add(span.step);
        }
    }
}

/// Rows longer than `W` elements and at most one block.
///
/// # Safety
/// As for [`reduce_rows`], with `W < span.count <= BLOCK`.
#[inline(always)]
unsafe fn block_rows<L: FoldLanes, const R: usize>(span: &RowSpan<L::Elem>, out: *mut L::Elem)
where
    L::Elem: TreeElement,
{
    let zero = <L::Elem as CanonicalFloat>::ZERO;
    let width = <L::Elem as TreeElement>::LANES;
    let groups = span.count / width;
    let tail = Tail::<L::Mask>::new(span.count % width, L::WIDTH);
    let mut x = span.source;

    for i in 0..span.rows {
        // SAFETY: the row is `groups * W` elements and the tail `tail` describes.
        unsafe {
            out.add(i).write(block::<L, R>(x, groups, tail) + zero);
            x = x.add(span.step);
        }
    }
}

/// Rows longer than one block: block sums through the binary counter, one stack for the run.
///
/// # Safety
/// As for [`reduce_rows`], with `span.count > BLOCK`.
#[inline(always)]
unsafe fn long_rows<L: FoldLanes, const R: usize>(span: &RowSpan<L::Elem>, out: *mut L::Elem)
where
    L::Elem: TreeElement,
{
    let zero = <L::Elem as CanonicalFloat>::ZERO;
    let width = <L::Elem as TreeElement>::LANES;
    let size = <L::Elem as TreeElement>::BLOCK;
    let whole = span.count / size;
    let rest = span.count % size;
    let whole_tail = Tail::<L::Mask>::new(0, L::WIDTH);
    let rest_tail = Tail::<L::Mask>::new(rest % width, L::WIDTH);
    let mut stack = [zero; STACK];
    let mut x = span.source;

    for i in 0..span.rows {
        let mut occupied = 0u64;
        // SAFETY: the row is `whole` blocks and `rest` more initialized elements.
        unsafe {
            for j in 0..whole {
                let sum = block::<L, R>(x.add(j * size), size / width, whole_tail);
                push(&mut stack, &mut occupied, sum);
            }
            if rest != 0 {
                let y = x.add(whole * size);
                let sum = if rest < width {
                    leaf_any::<L, R>(y, rest_tail)
                } else {
                    block::<L, R>(y, rest / width, rest_tail)
                };
                push(&mut stack, &mut occupied, sum);
            }

            out.add(i).write(finish(&stack, occupied) + zero);
            x = x.add(span.step);
        }
    }
}

/// `out[i] = mean(out[i])` over `rows` totals of `count` elements each.
///
/// # Safety
/// The caller's target features include `L`'s. `out` is `rows` initialized exclusive totals.
#[inline(always)]
pub(crate) unsafe fn scale<L: FoldLanes>(out: *mut L::Elem, rows: usize, count: usize)
where
    L::Elem: TreeElement,
{
    let mut i = 0;

    // SAFETY: `out` covers `rows` initialized totals.
    unsafe {
        if let Some(divisor) = <L::Elem as TreeElement>::divisor(count) {
            let by = L::splat(divisor);
            while i + L::WIDTH <= rows {
                L::load(out.add(i)).div(by).store(out.add(i));
                i += L::WIDTH;
            }
        } else {
            while i + L::WIDTH <= rows {
                L::load(out.add(i)).mean(count as f64).store(out.add(i));
                i += L::WIDTH;
            }
        }
        while i < rows {
            out.add(i).write(out.add(i).read().mean(count as f64));
            i += 1;
        }
    }
}
