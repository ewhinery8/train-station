//! The steps of the canonical tree that [`sum_leading`](crate::ops::shared::sum::leading)
//! runs on whole rows of adjacent outputs: the fold by halves of up to eight rows in
//! registers, and the block counter on rows of sums.

use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::fold::{FoldLanes, TreeElement};
use crate::ops::shared::sum::leading::Dest;

/// Rows one [`fold_lanes`] folds in registers.
pub(in crate::ops::shared) const FAN: usize = 8;

/// The rows of a fold: row `l` starts `l * step` elements from `base` and holds `cols`
/// outputs.
#[derive(Clone, Copy)]
pub(in crate::ops::shared) struct Rows<E> {
    pub base: *const E,
    pub step: usize,
    pub cols: usize,
}

/// The binary counter over block sums: slot `i` is the row of `cols` sums `i * row` elements
/// from `slots`.
#[derive(Clone, Copy)]
pub(in crate::ops::shared) struct Counter<E> {
    pub slots: *mut E,
    pub row: usize,
    pub cols: usize,
}

/// Folds rows `pick.0 + pick.1 * j` for `j < pick.2 <= 8` into `dest`.
///
/// # Safety
/// The caller's target features include `L`'s. The picked rows hold `rows.cols` initialized
/// elements each and `dest.to` is `dest.room >= rows.cols` exclusive elements.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn fold_lanes<L: FoldLanes>(
    rows: &Rows<L::Elem>,
    pick: (usize, usize, usize),
    dest: Dest<L::Elem>,
) where
    L::Elem: TreeElement,
{
    let (first, step, count) = pick;
    let mut picked = [rows.base; FAN];
    for (j, row) in picked.iter_mut().enumerate().take(count) {
        *row = rows.base.wrapping_add((first + step * j) * rows.step);
    }

    // SAFETY: forwarded contract: `count` rows of `cols` initialized elements.
    unsafe {
        match count {
            1 => fold_rows::<L, 1>(&picked, rows.cols, dest),
            2 => fold_rows::<L, 2>(&picked, rows.cols, dest),
            3 => fold_rows::<L, 3>(&picked, rows.cols, dest),
            4 => fold_rows::<L, 4>(&picked, rows.cols, dest),
            5 => fold_rows::<L, 5>(&picked, rows.cols, dest),
            6 => fold_rows::<L, 6>(&picked, rows.cols, dest),
            7 => fold_rows::<L, 7>(&picked, rows.cols, dest),
            _ => fold_rows::<L, 8>(&picked, rows.cols, dest),
        }
    }
}

/// The fold by halves of `P` rows, one register of outputs at a time.
///
/// # Safety
/// As for [`fold_lanes`]: the first `P` rows hold `cols` initialized elements.
#[inline(always)]
unsafe fn fold_rows<L: FoldLanes, const P: usize>(
    rows: &[*const L::Elem; FAN],
    cols: usize,
    dest: Dest<L::Elem>,
) where
    L::Elem: TreeElement,
{
    // `x + -0.0` is `x`; `x + 0.0` settles a sum.
    let bias = L::splat(if dest.settle {
        <L::Elem as CanonicalFloat>::ZERO
    } else {
        <L::Elem as TreeElement>::IDLE
    });
    let mut k = 0;

    // SAFETY: every row covers `cols` initialized elements and `dest.to` covers `cols`.
    unsafe {
        while k + L::WIDTH <= cols {
            fold_at::<L, P>(rows, k).add(bias).store(dest.to.add(k));
            k += L::WIDTH;
        }

        if k == cols {
            return;
        }
        if cols >= L::WIDTH {
            // The last register again, ending at the last output: same values, no mask.
            k = cols - L::WIDTH;
            fold_at::<L, P>(rows, k).add(bias).store(dest.to.add(k));
            return;
        }

        let mask = <L::Mask as LaneMask>::first_n(cols);
        let sums = fold_masked::<L, P>(rows, mask).add(bias);
        if dest.room >= L::WIDTH {
            sums.store(dest.to);
        } else {
            sums.store_masked(dest.to, mask);
        }
    }
}

/// The fold of `P` rows at output `at`: `lane[i] += lane[i + width]` for `width = 4, 2, 1`,
/// rows past `P` absent.
///
/// # Safety
/// The first `P` rows cover the register at `at`.
#[inline(always)]
unsafe fn fold_at<L: FoldLanes, const P: usize>(rows: &[*const L::Elem; FAN], at: usize) -> L
where
    L::Elem: TreeElement,
{
    // SAFETY: row zero covers the register at `at`.
    let mut lanes = [unsafe { L::load(rows[0].add(at)) }; FAN];
    for j in 1..P {
        // SAFETY: row `j < P` covers the register at `at`.
        lanes[j] = unsafe { L::load(rows[j].add(at)) };
    }

    halve::<L, P>(lanes)
}

/// [`fold_at`] for fewer outputs than one register.
///
/// # Safety
/// The first `P` rows cover the outputs of `mask`.
#[inline(always)]
unsafe fn fold_masked<L: FoldLanes, const P: usize>(
    rows: &[*const L::Elem; FAN],
    mask: L::Mask,
) -> L
where
    L::Elem: TreeElement,
{
    // SAFETY: the mask covers row zero's outputs.
    let mut lanes = [unsafe { L::load_masked(rows[0], mask) }; FAN];
    for j in 1..P {
        // SAFETY: the mask covers row `j`'s outputs.
        lanes[j] = unsafe { L::load_masked(rows[j], mask) };
    }

    halve::<L, P>(lanes)
}

/// The fold by halves of eight registers of which the first `P` are present.
#[inline(always)]
fn halve<L: FoldLanes, const P: usize>(mut lanes: [L; FAN]) -> L {
    let mut width = FAN / 2;
    while width >= 1 {
        for i in 0..width {
            if i + width < P {
                lanes[i] = lanes[i].add(lanes[i + width]);
            }
        }
        width /= 2;
    }

    lanes[0]
}

/// The counter's `push` on a row of block sums: `sums` leaves as the carried row.
///
/// # Safety
/// The caller's target features include `L`'s. `sums` and the counter's slots are scratch
/// rows of `counter.cols` rounded up to a register; `sums` and the occupied slots are
/// initialized that far.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn push_row<L: FoldLanes>(
    counter: &Counter<L::Elem>,
    occupied: &mut u64,
    sums: *mut L::Elem,
) where
    L::Elem: TreeElement,
{
    let mut slot = 0usize;

    // SAFETY: slots and `sums` are padded scratch rows of at least `cols` elements.
    unsafe {
        while *occupied & (1u64 << slot) != 0 {
            let held = counter.slots.add(slot * counter.row);
            let mut k = 0;
            while k < counter.cols {
                let carried = L::load(sums.add(k)).add(L::load(held.add(k)));
                carried.store(sums.add(k));
                k += L::WIDTH;
            }
            *occupied &= !(1u64 << slot);
            slot += 1;
        }

        let held = counter.slots.add(slot * counter.row);
        let mut k = 0;
        while k < counter.cols {
            L::load(sums.add(k)).store(held.add(k));
            k += L::WIDTH;
        }
    }
    *occupied |= 1u64 << slot;
}

/// The counter's `finish` into `sums`: the lowest slot plus each higher one in turn.
///
/// # Safety
/// As for [`push_row`], after at least one push.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn finish_row<L: FoldLanes>(
    counter: &Counter<L::Elem>,
    occupied: u64,
    sums: *mut L::Elem,
) where
    L::Elem: TreeElement,
{
    let lowest = occupied.trailing_zeros() as usize;
    let mut k = 0;

    // SAFETY: occupied slots are padded scratch rows that `push_row` wrote.
    unsafe {
        while k < counter.cols {
            let mut total = L::load(counter.slots.add(lowest * counter.row + k));
            let mut higher = occupied & !(1u64 << lowest);
            while higher != 0 {
                let slot = higher.trailing_zeros() as usize;
                total = total.add(L::load(counter.slots.add(slot * counter.row + k)));
                higher &= higher - 1;
            }
            total.store(sums.add(k));
            k += L::WIDTH;
        }
    }
}

/// `dest = sums + 0.0` (or `sums` unchanged when the destination is not settled) over
/// `cols` outputs.
///
/// # Safety
/// The caller's target features include `L`'s. `sums` covers `cols` initialized elements and
/// `dest.to` is `dest.room >= cols` exclusive elements.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn settle_row<L: FoldLanes>(
    sums: *const L::Elem,
    cols: usize,
    dest: Dest<L::Elem>,
) where
    L::Elem: TreeElement,
{
    let rows = [sums; FAN];
    // SAFETY: `sums` covers `cols` initialized elements; forwarded destination contract.
    unsafe { fold_rows::<L, 1>(&rows, cols, dest) };
}
