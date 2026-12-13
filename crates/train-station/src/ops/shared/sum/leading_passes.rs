//! Lane sums of [`sum_leading`](crate::ops::shared::sum::leading): each pass adds the steps of
//! one lane (or of a lane and its partner) across a run of adjacent outputs, in ascending
//! step order, reading at most eight source runs at once.

use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::fold::{FoldLanes, TreeElement};
use crate::ops::shared::sum::leading::Slab;

/// Steps one pass adds per destination register: one set of an eight-way first-level cache
/// holds the eight source runs when the step is a multiple of its way size.
const STREAMS: usize = 8;

/// Two lanes whose steps are `gap` elements apart, summed into `to`.
struct Pair<E> {
    to: *mut E,
    left: *const E,
    right: *const E,
    gap: usize,
}

/// One lane whose steps are `gap` elements apart, summed into `to`.
struct Lane<E> {
    to: *mut E,
    source: *const E,
    gap: usize,
}

/// Sums the lanes of one block into `held`: every lane into its row, or, `paired`, lanes
/// `l` and `l + W / 2` into row `l`.
///
/// A whole-step strip sums adjoining lanes with the same step count in one run: the lanes
/// the partial group reaches, then the others. A narrower strip sums lane by lane. Either
/// way lanes are written in ascending order: a run's last register may spill into the next
/// lane's row, which is written afterwards.
///
/// # Safety
/// The caller's target features include `L`'s. `part` is one block of more than `2 W`
/// steps of `part.cols` initialized elements, and `held` is `W` rows of `part.cols`
/// elements plus a register of padding.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn lane_sums<L: FoldLanes>(
    part: &Slab<L::Elem>,
    paired: bool,
    held: *mut L::Elem,
) where
    L::Elem: TreeElement,
{
    let width = <L::Elem as TreeElement>::LANES;
    let half = width / 2;
    let (groups, rest) = (part.extent / width, part.extent % width);
    let terms = |lane: usize| groups + usize::from(lane < rest);
    let gap = width * part.stride;
    let flat = part.cols == part.stride;
    let rows = if paired { half } else { width };
    let split = if paired { rest % half } else { rest };
    let jobs = if flat {
        1 + usize::from(split != 0)
    } else {
        rows
    };

    for j in 0..jobs {
        // Lanes `first..last` (and their partners) share their step counts.
        let (first, last) = if !flat {
            (j, j + 1)
        } else if j + 1 == jobs {
            (if jobs == 2 { split } else { 0 }, rows)
        } else {
            (0, split)
        };
        let to = held.wrapping_add(first * part.cols);
        let from = part.source.wrapping_add(first * part.stride);
        let count = (last - first) * part.cols;
        // SAFETY: the lanes named have their initialized steps `W` steps apart; `held`
        // covers their rows and the padding.
        unsafe {
            if paired {
                let run = Pair {
                    to,
                    left: from,
                    right: from.wrapping_add(half * part.stride),
                    gap,
                };
                pair::<L>(&run, count, (terms(first), terms(first + half)));
            } else {
                let lane = Lane {
                    to,
                    source: from,
                    gap,
                };
                streams::<L>(&lane, count, terms(first));
            }
        }
    }
}

/// `to[i] = (left[i] + left[i + gap] + ...) + (right[i] + right[i + gap] + ...)` for
/// `i < count`: two lanes' ascending sums of `terms.0` and `terms.1` steps (two to four
/// each) and their sum. The run's last partial register is written whole.
///
/// # Safety
/// The caller's target features include `L`'s. Both lanes cover `count` initialized elements
/// at each of their steps, and `run.to` covers `count` rounded up to a register.
#[inline(always)]
unsafe fn pair<L: FoldLanes>(run: &Pair<L::Elem>, count: usize, terms: (usize, usize))
where
    L::Elem: TreeElement,
{
    // SAFETY: forwarded contract. A lane has as many steps as its partner or one more.
    unsafe {
        match terms {
            (2, 2) => pair_pass::<L, 2, 2>(run, count),
            (3, 2) => pair_pass::<L, 3, 2>(run, count),
            (3, 3) => pair_pass::<L, 3, 3>(run, count),
            (4, 3) => pair_pass::<L, 4, 3>(run, count),
            _ => pair_pass::<L, 4, 4>(run, count),
        }
    }
}

/// [`pair`] for `A` steps of the left lane and `B` of the right.
///
/// # Safety
/// As for [`pair`].
#[inline(always)]
unsafe fn pair_pass<L: FoldLanes, const A: usize, const B: usize>(run: &Pair<L::Elem>, count: usize)
where
    L::Elem: TreeElement,
{
    let mut i = 0;

    // SAFETY: both lanes cover `count` initialized elements at each of their steps; `to`
    // covers `count` rounded up to a register.
    unsafe {
        while i + L::WIDTH <= count {
            let mut left = L::load(run.left.add(i));
            for k in 1..A {
                left = left.add(L::load(run.left.add(k * run.gap + i)));
            }
            let mut right = L::load(run.right.add(i));
            for k in 1..B {
                right = right.add(L::load(run.right.add(k * run.gap + i)));
            }
            left.add(right).store(run.to.add(i));
            i += L::WIDTH;
        }

        if i < count {
            let mask = <L::Mask as LaneMask>::first_n(count - i);
            let mut left = L::load_masked(run.left.add(i), mask);
            for k in 1..A {
                left = left.add(L::load_masked(run.left.add(k * run.gap + i), mask));
            }
            let mut right = L::load_masked(run.right.add(i), mask);
            for k in 1..B {
                right = right.add(L::load_masked(run.right.add(k * run.gap + i), mask));
            }
            left.add(right).store(run.to.add(i));
        }
    }
}

/// `to[i] = source[i] + source[i + gap] + ...` over `terms` steps in ascending order, eight
/// steps a pass. The run's last partial register is written whole.
///
/// # Safety
/// The caller's target features include `L`'s. The lane covers `count` initialized elements
/// at each of its `terms` steps, and `lane.to` covers `count` rounded up to a register.
#[inline(always)]
unsafe fn streams<L: FoldLanes>(lane: &Lane<L::Elem>, count: usize, terms: usize)
where
    L::Elem: TreeElement,
{
    let mut resume = false;
    let mut k = 0;

    while k < terms {
        let n = STREAMS.min(terms - k);
        let x = lane.source.wrapping_add(k * lane.gap);
        // The first operand is the destination when it already holds a partial sum.
        let (head, rest, sources) = if resume {
            (lane.to.cast_const(), x, n + 1)
        } else {
            (x, x.wrapping_add(lane.gap), n)
        };
        let run = Run {
            to: lane.to,
            head,
            rest,
            gap: lane.gap,
        };
        // SAFETY: steps `k..k + n` are initialized; forwarded padding contract.
        unsafe {
            match sources {
                1 => pass::<L, 1>(&run, count, resume),
                2 => pass::<L, 2>(&run, count, resume),
                3 => pass::<L, 3>(&run, count, resume),
                4 => pass::<L, 4>(&run, count, resume),
                5 => pass::<L, 5>(&run, count, resume),
                6 => pass::<L, 6>(&run, count, resume),
                7 => pass::<L, 7>(&run, count, resume),
                8 => pass::<L, 8>(&run, count, resume),
                _ => pass::<L, 9>(&run, count, resume),
            }
        }
        k += n;
        resume = true;
    }
}

/// One pass of [`streams`]: `to = head + rest[0] + rest[gap] + ...`.
struct Run<E> {
    to: *mut E,
    head: *const E,
    rest: *const E,
    gap: usize,
}

/// One pass over `N` operands. `whole` says the first operand may be read a whole register
/// past `count` (it is the padded destination).
///
/// # Safety
/// Every operand covers `count` initialized elements, the first a whole register past them
/// when `whole`; `run.to` covers `count` rounded up to a register.
#[inline(always)]
unsafe fn pass<L: FoldLanes, const N: usize>(run: &Run<L::Elem>, count: usize, whole: bool)
where
    L::Elem: TreeElement,
{
    let mut i = 0;

    // SAFETY: every operand covers `count` initialized elements; `to` covers `count` rounded
    // up to a register.
    unsafe {
        while i + L::WIDTH <= count {
            let mut sum = L::load(run.head.add(i));
            for k in 1..N {
                sum = sum.add(L::load(run.rest.add((k - 1) * run.gap + i)));
            }
            sum.store(run.to.add(i));
            i += L::WIDTH;
        }

        if i < count {
            let mask = <L::Mask as LaneMask>::first_n(count - i);
            let mut sum = if whole {
                L::load(run.head.add(i))
            } else {
                L::load_masked(run.head.add(i), mask)
            };
            for k in 1..N {
                sum = sum.add(L::load_masked(run.rest.add((k - 1) * run.gap + i), mask));
            }
            sum.store(run.to.add(i));
        }
    }
}
