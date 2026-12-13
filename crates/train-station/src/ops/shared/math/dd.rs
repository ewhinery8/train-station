//! Scalar double-double arithmetic (an unevaluated sum `high + low`, about 106 bits).
//!
//! Plain IEEE f64 add, sub, mul and compare in a fixed order: no FMA, no host libm. The
//! product splits operands with Veltkamp's constant, so every result is the same on every
//! host. Used only by outlined repair paths, never by a hot lane loop.

use super::wide::{LOG2_E, ROUND_MAGIC};

/// `2^27 + 1`: Veltkamp's splitting constant for a 53-bit significand.
const SPLITTER: f64 = 134_217_729.0;
/// `ln 2` as three parts: `LN2_FIRST` and `LN2_SECOND` carry 41 bits each, so `n * part` is
/// exact for `|n| < 2^12`; `LN2_THIRD` rounds the rest. The sum is `ln 2` to about `1e-41`.
const LN2_FIRST: f64 = f64::from_bits(0x3fe6_2e42_fefa_3000);
const LN2_SECOND: f64 = f64::from_bits(0x3d53_de6a_f278_e000);
const LN2_THIRD: f64 = f64::from_bits(0x3ac9_cc01_f97b_57a0);
/// `1/k!` for `k = 0..=29` as `(high, low)`.
const RECIPROCAL_FACTORIAL: [(f64, f64); 30] = [
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ), // 1/0!
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ), // 1/1!
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x0000000000000000),
    ), // 1/2!
    (
        f64::from_bits(0x3fc5555555555555),
        f64::from_bits(0x3c65555555555555),
    ), // 1/3!
    (
        f64::from_bits(0x3fa5555555555555),
        f64::from_bits(0x3c45555555555555),
    ), // 1/4!
    (
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0x3c01111111111111),
    ), // 1/5!
    (
        f64::from_bits(0x3f56c16c16c16c17),
        f64::from_bits(0xbbef49f49f49f49f),
    ), // 1/6!
    (
        f64::from_bits(0x3f2a01a01a01a01a),
        f64::from_bits(0x3b6a01a01a01a01a),
    ), // 1/7!
    (
        f64::from_bits(0x3efa01a01a01a01a),
        f64::from_bits(0x3b3a01a01a01a01a),
    ), // 1/8!
    (
        f64::from_bits(0x3ec71de3a556c734),
        f64::from_bits(0xbb6c154f8ddc6c00),
    ), // 1/9!
    (
        f64::from_bits(0x3e927e4fb7789f5c),
        f64::from_bits(0x3b3cbbc05b4fa99a),
    ), // 1/10!
    (
        f64::from_bits(0x3e5ae64567f544e4),
        f64::from_bits(0xbafc062e06d1f209),
    ), // 1/11!
    (
        f64::from_bits(0x3e21eed8eff8d898),
        f64::from_bits(0xbac2aec959e14c06),
    ), // 1/12!
    (
        f64::from_bits(0x3de6124613a86d09),
        f64::from_bits(0x3a8f28e0cc748ebe),
    ), // 1/13!
    (
        f64::from_bits(0x3da93974a8c07c9d),
        f64::from_bits(0x3a305d6f8a2efd1f),
    ), // 1/14!
    (
        f64::from_bits(0x3d6ae7f3e733b81f),
        f64::from_bits(0x39e1d8656b0ee8cb),
    ), // 1/15!
    (
        f64::from_bits(0x3d2ae7f3e733b81f),
        f64::from_bits(0x39a1d8656b0ee8cb),
    ), // 1/16!
    (
        f64::from_bits(0x3ce952c77030ad4a),
        f64::from_bits(0x398ac981465ddc6c),
    ), // 1/17!
    (
        f64::from_bits(0x3ca6827863b97d97),
        f64::from_bits(0x394eec01221a8b0b),
    ), // 1/18!
    (
        f64::from_bits(0x3c62f49b46814157),
        f64::from_bits(0x38f2650f61dbdcb4),
    ), // 1/19!
    (
        f64::from_bits(0x3c1e542ba4020225),
        f64::from_bits(0x387ea72b4afe3c2f),
    ), // 1/20!
    (
        f64::from_bits(0x3bd71b8ef6dcf572),
        f64::from_bits(0xb87d043ae40c4647),
    ), // 1/21!
    (
        f64::from_bits(0x3b90ce396db7f853),
        f64::from_bits(0xb83aebcdbd20331c),
    ), // 1/22!
    (
        f64::from_bits(0x3b4761b41316381a),
        f64::from_bits(0xb7d3423c7d91404f),
    ), // 1/23!
    (
        f64::from_bits(0x3aff2cf01972f578),
        f64::from_bits(0xb789ada5fcc1ab14),
    ), // 1/24!
    (
        f64::from_bits(0x3ab3f3ccdd165fa9),
        f64::from_bits(0xb7458ddadf344487),
    ), // 1/25!
    (
        f64::from_bits(0x3a688e85fc6a4e5a),
        f64::from_bits(0xb7071c37ebd16540),
    ), // 1/26!
    (
        f64::from_bits(0x3a1d1ab1c2dccea3),
        f64::from_bits(0x36a054d0c78aea14),
    ), // 1/27!
    (
        f64::from_bits(0x39d0a18a2635085d),
        f64::from_bits(0x366b9e2e28e1aa54),
    ), // 1/28!
    (
        f64::from_bits(0x398259f98b4358ad),
        f64::from_bits(0x362eaf8c39dd9bc5),
    ), // 1/29!
];

/// `high + low` with `|low| <= ulp(high) / 2` after normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DoubleDouble {
    pub(crate) high: f64,
    pub(crate) low: f64,
}

impl DoubleDouble {
    #[inline(always)]
    pub(crate) const fn from_f64(value: f64) -> Self {
        Self {
            high: value,
            low: 0.0,
        }
    }

    #[inline(always)]
    const fn from_pair(pair: (f64, f64)) -> Self {
        Self {
            high: pair.0,
            low: pair.1,
        }
    }

    /// Exact `left + right` (Knuth two-sum).
    #[inline(always)]
    pub(crate) fn sum_exact(left: f64, right: f64) -> Self {
        let sum = left + right;
        let virtual_right = sum - left;
        let virtual_left = sum - virtual_right;
        Self {
            high: sum,
            low: (left - virtual_left) + (right - virtual_right),
        }
    }

    /// Exact `left + right` when `|left| >= |right|` or `left` is zero.
    #[inline(always)]
    fn sum_ordered(left: f64, right: f64) -> Self {
        let sum = left + right;
        Self {
            high: sum,
            low: right - (sum - left),
        }
    }

    /// Exact `left * right` (Dekker product on Veltkamp halves).
    #[inline(always)]
    fn product_exact(left: f64, right: f64) -> Self {
        let product = left * right;
        let (left_high, left_low) = split(left);
        let (right_high, right_low) = split(right);
        Self {
            high: product,
            low: ((left_high * right_high - product)
                + left_high * right_low
                + left_low * right_high)
                + left_low * right_low,
        }
    }

    #[inline(always)]
    pub(crate) fn negate(self) -> Self {
        Self {
            high: -self.high,
            low: -self.low,
        }
    }

    /// Accurate sum (two exact sums, relative error about `3 * 2^-106`), safe under cancellation.
    #[inline(always)]
    pub(crate) fn add(self, other: Self) -> Self {
        let high = Self::sum_exact(self.high, other.high);
        let low = Self::sum_exact(self.low, other.low);
        let carried = Self::sum_ordered(high.high, high.low + low.high);
        Self::sum_ordered(carried.high, carried.low + low.low)
    }

    #[inline(always)]
    pub(crate) fn sub(self, other: Self) -> Self {
        self.add(other.negate())
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        let product = Self::product_exact(self.high, other.high);
        Self::sum_ordered(
            product.high,
            product.low + (self.high * other.low + self.low * other.high),
        )
    }

    /// `self * 2^exponent` for an integral `exponent` that keeps both words normal.
    #[inline(always)]
    fn scale_power_of_two(self, exponent: f64) -> Self {
        let scale = f64::from_bits(((exponent as i64 + 1023) as u64) << 52);
        Self {
            high: self.high * scale,
            low: self.low * scale,
        }
    }

    /// `high + low` rounded to one f64.
    #[inline(always)]
    pub(crate) fn value(self) -> f64 {
        self.high + self.low
    }
}

#[inline(always)]
fn split(value: f64) -> (f64, f64) {
    let scaled = SPLITTER * value;
    let high = scaled - (scaled - value);
    (high, value - high)
}

/// `exp(x)` for `|x| <= ln2 / 2 + 1e-3`: Taylor series through `x^26 / 26!` (truncation below
/// `1e-34`), Horner in double-double.
#[inline(always)]
fn exp_reduced(x: DoubleDouble) -> DoubleDouble {
    let mut accumulator = DoubleDouble::from_pair(RECIPROCAL_FACTORIAL[26]);
    let mut index = 26;
    while index > 0 {
        index -= 1;
        accumulator = accumulator
            .mul(x)
            .add(DoubleDouble::from_pair(RECIPROCAL_FACTORIAL[index]));
    }
    accumulator
}

/// `exp(x) - 1 = x * sum_{j=1..29} x^(j-1) / j!` for `|x| <= 0.7`, with the leading factor `x`
/// kept exact so a tiny `x` has full relative accuracy.
#[inline(always)]
pub(crate) fn expm1_small(x: DoubleDouble) -> DoubleDouble {
    let mut accumulator = DoubleDouble::from_pair(RECIPROCAL_FACTORIAL[29]);
    let mut index = 29;
    while index > 1 {
        index -= 1;
        accumulator = accumulator
            .mul(x)
            .add(DoubleDouble::from_pair(RECIPROCAL_FACTORIAL[index]));
    }
    accumulator.mul(x)
}

/// `exp(x)` for a double-double `x` in `[-700, 0]`: reduce by `n * ln 2` with a three-part
/// `ln 2`, sum the Taylor series, scale by the exact `2^n`.
#[inline(always)]
pub(crate) fn exp_nonpositive(x: DoubleDouble) -> DoubleDouble {
    let shifted = x.high * LOG2_E + ROUND_MAGIC;
    let multiple = shifted - ROUND_MAGIC;
    let reduced = x
        .add(DoubleDouble::from_f64(-multiple * LN2_FIRST))
        .add(DoubleDouble::from_f64(-multiple * LN2_SECOND))
        .add(DoubleDouble::product_exact(-multiple, LN2_THIRD));
    exp_reduced(reduced).scale_power_of_two(multiple)
}
