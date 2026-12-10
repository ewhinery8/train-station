//! Double-precision halves of an F32 register, for bodies that must keep an
//! f64 intermediate (no host libm, no per-lane scalar loop).
//!
//! A [`Lanes`](crate::ops::shared::lanes::Lanes) register widens to
//! `Lanes::HALVES` values of its
//! [`WideLanes`] type. Every operation is one IEEE f64 operation per lane (no fused multiply-add), so scalar, SSE2, AVX2 and AVX-512 give the
//! same bits for the same body.

/// F64 SIMD register abstraction. Methods are `#[inline(always)]` so they
/// compile inside the caller's `#[target_feature]` region.
pub(crate) trait WideLanes: Copy {
    /// Per-lane compare result for [`WideLanes::select`].
    type Mask: Copy;
    fn splat(value: f64) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn abs(self) -> Self;
    fn neg(self) -> Self;
    /// Ordered compares: a NaN operand gives a clear lane.
    fn cmpeq(self, rhs: Self) -> Self::Mask;
    fn cmplt(self, rhs: Self) -> Self::Mask;
    fn cmple(self, rhs: Self) -> Self::Mask;
    fn cmpgt(self, rhs: Self) -> Self::Mask;
    fn cmpge(self, rhs: Self) -> Self::Mask;
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self;
    /// Each lane's 64-bit pattern shifted left by 52 (wrapping), as a pattern.
    ///
    /// With a lane of `n + 1.5 * 2^52` (integral `|n| < 2^50`) this leaves `n`
    /// in the exponent field, ready for [`WideLanes::add_bits`].
    fn shl52_bits(self) -> Self;
    /// Wrapping 64-bit integer add of the two patterns.
    fn add_bits(self, rhs: Self) -> Self;
    /// Each lane's 64-bit pattern shifted right by 52 (logical), as a pattern: the sign and
    /// exponent field of a value as a small integer, ready for [`WideLanes::add_bits`] with
    /// `2^52`'s pattern.
    fn shr52_bits(self) -> Self;
    /// Bitwise AND of the two patterns.
    fn and_bits(self, rhs: Self) -> Self;
    /// Correctly rounded square root of each lane (IEEE: `-0` stays `-0`, a negative lane is NaN).
    fn sqrt(self) -> Self;
}

/// Each lane rounded toward zero, from IEEE add, subtract and ordered compares only (so the
/// SSE2 and scalar registers need no rounding instruction): `|x| + 2^52 - 2^52` is `|x|` rounded
/// to nearest even for `|x| < 2^52`, one less when that rounded up, and the sign is put back
/// (`-0.5` gives `-0`). A zero, an infinity, a NaN and a lane at or above `2^52` (already
/// integral) pass through unchanged.
#[inline(always)]
pub(crate) fn trunc_wide<W: WideLanes>(value: W) -> W
where
    W::Mask: crate::ops::shared::lanes::LaneMask,
{
    use crate::ops::shared::lanes::LaneMask;

    let magnitude = value.abs();
    let two52 = W::splat(4_503_599_627_370_496.0);
    let nearest = magnitude.add(two52).sub(two52);
    let rounded_up = W::select(nearest.cmpgt(magnitude), W::splat(1.0), W::splat(0.0));
    let down = nearest.sub(rounded_up);
    let signed = W::select(value.cmplt(W::splat(0.0)), down.neg(), down);
    let inside = magnitude.cmplt(two52).and(magnitude.cmpgt(W::splat(0.0)));

    W::select(inside, signed, value)
}

/// One f64 formula of one value, applied to every half of an F32 register.
pub(crate) trait WideUnary: Copy {
    fn apply<W: WideLanes>(self, value: W) -> W;
}

/// One f64 formula of two values, applied to every half of two F32 registers.
pub(crate) trait WideBinary: Copy {
    fn apply<W: WideLanes>(self, left: W, right: W) -> W;
}

/// One f64 formula of three values, applied to every half of three F32 registers.
pub(crate) trait WideTernary: Copy {
    #[allow(clippy::too_many_arguments)]
    fn apply<W: WideLanes>(self, first: W, second: W, third: W) -> W;
}

/// Scalar lane: one f64. Used for strided walks and tails without a vector register.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x1(pub(crate) f64);

impl WideLanes for F64x1 {
    type Mask = bool;
    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self(value)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> bool {
        self.0 < rhs.0
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> bool {
        self.0 <= rhs.0
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> bool {
        self.0 > rhs.0
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> bool {
        self.0 >= rhs.0
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn shl52_bits(self) -> Self {
        Self(f64::from_bits(self.0.to_bits() << 52))
    }

    #[inline(always)]
    fn add_bits(self, rhs: Self) -> Self {
        Self(f64::from_bits(
            self.0.to_bits().wrapping_add(rhs.0.to_bits()),
        ))
    }

    #[inline(always)]
    fn shr52_bits(self) -> Self {
        Self(f64::from_bits(self.0.to_bits() >> 52))
    }

    #[inline(always)]
    fn and_bits(self, rhs: Self) -> Self {
        Self(f64::from_bits(self.0.to_bits() & rhs.0.to_bits()))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
}
