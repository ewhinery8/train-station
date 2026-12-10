//! Stable `log(exp(a) + exp(b))` in packed f64 lanes, with an outlined double-double repair.
//!
//! `larger + ln(1 + exp(-gap))` is one f64 formula per lane, evaluated with the in-crate
//! `exp` and `log1p` of [`math_wide`](super::wide): no host libm, and the same bits on
//! scalar, SSE2, AVX2 and AVX-512 for the same inputs.
//!
//! Rounding that sum once is not enough near the zero crossing. For a negative `larger` in
//! `[-ln 2, 0)` the correction `ln(1 + exp(-gap))` approaches `-larger`, the two cancel, and an
//! f64 sum keeps about `1e-16 * |larger|` of absolute error. That exceeds an f32 ULP once the
//! result is below about `2e-9 * |larger|` and is hundreds of ULPs at `1e-11`. Over every f32
//! pair the smallest reachable `|result| / |larger|` is `1.19e-17` (`larger = 0xbf2273ab`, other
//! operand `0xbf415f66`, result `-7.55e-18`; exhaustive search over every negative f32 `larger`
//! in `[-0.7, 0)`; below `-0.7` the result is at least `0.0098 * |larger|`).
//!
//! A lane whose f32 result is below `1/64` of its negative `larger` operand is "near the root".
//! Outside that set the f64 sum has relative error under `1e-10`: the error of the correction
//! (`1.6e-13`, the series tail) times `65`. Measured `9.8e-12` against 160-digit Decimal on
//! 29,628 pairs on the unrepaired side of the threshold, `1.6e-4` of an f32 ULP. Near the root an
//! outlined scalar body recomputes `larger + ln(1 + exp(-gap))` with the gap held exactly as a
//! double-double and the logarithm refined by one Newton step on a double-double `expm1`. Its
//! measured error is at most `1.3e-29 * |larger|` over the 1,563 smallest-result pairs (`1.1e-12`
//! of the smallest result, `2e-5` of an f32 ULP), and it equals the correctly rounded f64 on
//! 60,000 random near-root pairs.

use super::dd::{DoubleDouble, exp_nonpositive, expm1_small};
use super::wide::{exp_neg, log1p_unit};
use crate::ops::shared::lanes::{F64x1, LaneMask, Lanes, WideBinary, WideLanes, WideTernary};

const QUIET_NAN: f32 = f32::from_bits(0x7fc0_0000);
/// A result with `|result| * RATIO < |larger|` and `larger < 0` is repaired.
const NEAR_ROOT_RATIO: f32 = 64.0;
/// Widest register the repair stages in a stack array (AVX-512).
const MAX_LANES: usize = 16;

/// The f64 formula `larger + ln(1 + exp(-|left - right|))` for one half register.
///
/// A NaN gap (equal infinities, NaN operands) is treated as zero: equal infinities then give
/// `larger + ln 2 = larger` without forming `Inf - Inf`, and NaN operands are replaced by the
/// caller.
#[derive(Clone, Copy)]
struct LogAddExpWide;

impl WideBinary for LogAddExpWide {
    #[inline(always)]
    fn apply<W: WideLanes>(self, left: W, right: W) -> W {
        let larger = W::select(right.cmpgt(left), right, left);
        let gap = left.sub(right).abs();
        let gap = W::select(gap.cmpeq(gap), gap, W::splat(0.0));
        larger.add(log1p_unit(exp_neg(gap)))
    }
}

/// Stable `log(exp(a)+exp(b))`. Equal infinities return `left` and skip `Inf-Inf`; either NaN
/// gives canonical quiet NaN.
#[inline(always)]
pub(crate) fn logaddexp_lanes<L: Lanes>(left: L, right: L) -> L {
    let value = left.map_wide_pair(right, LogAddExpWide);
    let larger = L::select(right.cmpgt(left), right, left);

    let near_root = larger.cmplt(L::splat(0.0)).and(
        value
            .abs()
            .mul(L::splat(NEAR_ROOT_RATIO))
            .cmplt(larger.abs()),
    );

    let value = if near_root.any() {
        repair_near_root(left, right, value)
    } else {
        value
    };

    let nan = left.cmpne(left).or(right.cmpne(right));
    L::select(nan, L::splat(QUIET_NAN), value)
}

/// The packed f64 formula for one pair, before the near-root test and the f32 rounding.
#[cfg(test)]
pub(crate) fn body_f64(left: f32, right: f32) -> f64 {
    LogAddExpWide
        .apply(F64x1(f64::from(left)), F64x1(f64::from(right)))
        .0
}

/// Stage the registers in arrays and recompute the near-root lanes outlined, so the hot loop
/// keeps no operand live across the rare branch.
#[inline(always)]
fn repair_near_root<L: Lanes>(left: L, right: L, value: L) -> L {
    const { assert!(L::WIDTH <= MAX_LANES) };

    let mut lefts = [0.0f32; MAX_LANES];
    let mut rights = [0.0f32; MAX_LANES];
    let mut values = [0.0f32; MAX_LANES];

    // SAFETY: the width bound covers the arrays, and every active lane is written.
    unsafe {
        left.store(lefts.as_mut_ptr());
        right.store(rights.as_mut_ptr());
        value.store(values.as_mut_ptr());
    }

    repair_slice(
        &lefts[..L::WIDTH],
        &rights[..L::WIDTH],
        &mut values[..L::WIDTH],
    );

    // SAFETY: `values` holds one f32 per active lane.
    unsafe { L::load(values.as_ptr()) }
}

#[cold]
#[inline(never)]
fn repair_slice(lefts: &[f32], rights: &[f32], values: &mut [f32]) {
    for ((&left, &right), value) in lefts.iter().zip(rights).zip(values.iter_mut()) {
        let larger = if right > left { right } else { left };
        if larger < 0.0 && value.abs() * NEAR_ROOT_RATIO < larger.abs() {
            *value = near_root_f32(left, right);
        }
    }
}

/// `left`, `right` finite with `max(left, right)` in `[-0.71, 0)`: the correctly rounded
/// `ln(exp(left) + exp(right))` to within `1e-14` of an f32 ULP.
///
/// `gap` is exact (two f32 values fit a double-double sum). `decay = exp(-gap)` and a first
/// `guess = ln(1 + decay)` from the packed body are refined by `ln(1 + e)`, where
/// `e = (decay - expm1(guess)) / exp(guess)`: `expm1` keeps the leading factor exact, so the
/// residual is relative to `decay` however small it is.
pub(crate) fn near_root_f32(left: f32, right: f32) -> f32 {
    near_root_f64(left, right) as f32
}

/// [`near_root_f32`] before the final rounding: the double-double result rounded to one f64.
pub(crate) fn near_root_f64(left: f32, right: f32) -> f64 {
    let (larger, smaller) = if right > left {
        (f64::from(right), f64::from(left))
    } else {
        (f64::from(left), f64::from(right))
    };

    let gap = DoubleDouble::sum_exact(larger, -smaller);
    let decay = exp_nonpositive(gap.negate());
    let guess = log1p_unit(F64x1(decay.high)).0;
    let growth = expm1_small(DoubleDouble::from_f64(guess));
    let relative = decay.sub(growth).value() / (1.0 + growth.high);
    let logarithm = DoubleDouble::sum_exact(guess, relative - 0.5 * relative * relative);
    let total = DoubleDouble::sum_exact(larger, logarithm.high);
    total.high + (total.low + logarithm.low)
}

/// `sigma(z) = 1 / (1 + exp(-z))` without a cancelling `1 - sigma`: the larger piece is
/// `1 / (1 + d)` and the smaller `d / (1 + d)` with `d = exp(-|z|)`. NaN stays NaN; `z = 0`
/// of either sign is exactly one half.
#[inline(always)]
fn logistic<W: WideLanes>(z: W) -> W {
    let decay = exp_neg(z.abs());
    let large = W::splat(1.0).div(W::splat(1.0).add(decay));
    W::select(z.cmpge(W::splat(0.0)), large, decay.mul(large))
}

/// `seed * sigma(left - right)` (`LEFT`) or `seed * sigma(right - left)` for one half register.
///
/// The difference is formed in f64, where two f32 operands subtract exactly for gaps up to
/// `2^29`, and the product is rounded to f32 once. An f32 `left - right` loses up to
/// `2^-24 |z|` of relative accuracy in the exponent and a rounded f32 weight loses its
/// subnormal bits before a large seed multiplies them.
#[derive(Clone, Copy)]
struct SeededLogistic<const LEFT: bool>;

impl<const LEFT: bool> WideTernary for SeededLogistic<LEFT> {
    #[inline(always)]
    fn apply<W: WideLanes>(self, seed: W, left: W, right: W) -> W {
        let difference = if LEFT {
            left.sub(right)
        } else {
            right.sub(left)
        };
        seed.mul(logistic(difference))
    }
}

/// Seeded derivative with respect to the left operand, `seed * sigma(left - right)`.
#[inline(always)]
pub(crate) fn logaddexp_left_gradient<L: Lanes>(seed: L, left: L, right: L) -> L {
    seed.map_wide_triple(left, right, SeededLogistic::<true>)
}

/// Seeded derivative with respect to the right operand, `seed * sigma(right - left)`.
#[inline(always)]
pub(crate) fn logaddexp_right_gradient<L: Lanes>(seed: L, left: L, right: L) -> L {
    seed.map_wide_triple(left, right, SeededLogistic::<false>)
}

/// F64 forward form. The existing F32 formula and its certified repair are unchanged.
#[inline(always)]
pub(crate) fn logaddexp_f64<L>(left: L, right: L) -> L
where
    L: crate::ops::shared::lane_ops::LaneOps<Elem = f64> + WideLanes,
{
    use crate::ops::shared::lane_ops::LaneOps;

    let value = forward_f64(left, right);
    let near_root = root_candidate(left, right, value);

    if !<L as LaneOps>::cmpne(near_root, <L as LaneOps>::splat(0.0)).any() {
        return value;
    }

    repair_f64(left, right, value)
}

#[inline(always)]
fn root_candidate<W: WideLanes>(left: W, right: W, value: W) -> W {
    let larger = W::select(right.cmpgt(left), right, left);
    let near = W::select(
        value.abs().mul(W::splat(8.0)).cmplt(larger.abs()),
        W::splat(1.0),
        W::splat(0.0),
    );
    W::select(larger.cmplt(W::splat(0.0)), near, W::splat(0.0))
}

#[inline(always)]
fn forward_f64<W: WideLanes>(left: W, right: W) -> W {
    let larger = W::select(right.cmpgt(left), right, left);
    let gap = left.sub(right).abs();
    let gap = W::select(gap.cmpeq(gap), gap, W::splat(0.0));

    let decay = super::exp_f64::exp_f64(gap.neg());
    let value = larger.add(super::log_f64::log1p_f64(decay));

    let value = W::select(left.cmpeq(left), value, W::splat(f64::NAN));
    W::select(right.cmpeq(right), value, W::splat(f64::NAN))
}

#[cold]
#[inline(never)]
fn repair_f64<L: crate::ops::shared::lane_ops::LaneOps<Elem = f64>>(
    left: L,
    right: L,
    value: L,
) -> L {
    const { assert!(L::WIDTH <= 8) };

    let mut lefts = [0.0; 8];
    let mut rights = [0.0; 8];
    let mut values = [0.0; 8];

    // SAFETY: the arrays cover every active lane; all three registers are initialized.
    unsafe {
        left.store(lefts.as_mut_ptr());
        right.store(rights.as_mut_ptr());
        value.store(values.as_mut_ptr());
    }

    for index in 0..L::WIDTH {
        let (larger, smaller) = if rights[index] > lefts[index] {
            (rights[index], lefts[index])
        } else {
            (lefts[index], rights[index])
        };

        // The double-double exponential's range is [-700, 0]. Outside it the ordinary
        // F64 body retains the subnormal exponential instead of entering that reduction.
        if larger < 0.0 && values[index].abs() * 8.0 < larger.abs() && smaller >= -700.0 {
            let high = DoubleDouble::from_f64(larger);
            let change = if larger >= -0.5 {
                expm1_small(high)
            } else {
                exp_nonpositive(high).sub(DoubleDouble::from_f64(1.0))
            };

            let residual = change.add(exp_nonpositive(DoubleDouble::from_f64(smaller)));
            let logarithm = super::log_f64::log1p_f64(F64x1(residual.high)).0;
            values[index] =
                DoubleDouble::sum_exact(logarithm, residual.low / (1.0 + residual.high)).value();
        }
    }

    // SAFETY: each active output lane was initialized by the store above.
    unsafe { L::load(values.as_ptr()) }
}

/// F64 logistic weight, with neither an overflowing positive exponential nor `1 - sigma`.
#[inline(always)]
pub(crate) fn logaddexp_weight_f64<W: WideLanes>(left: W, right: W) -> W {
    let difference = left.sub(right);
    let decay = super::exp_f64::exp_f64(difference.abs().neg());
    let large = W::splat(1.0).div(W::splat(1.0).add(decay));
    W::select(difference.cmpge(W::splat(0.0)), large, decay.mul(large))
}
