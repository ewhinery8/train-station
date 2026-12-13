//! The integer element trait and its implementations for the ten integer widths.

use std::ops::{BitAnd, BitOr, BitXor, Not};

/// An integer element: Bool runs as `u8`. Wrapping arithmetic is explicit, so a debug build
/// and a release build agree.
pub(crate) trait IntElement:
    Copy
    + Ord
    + Send
    + Sync
    + 'static
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    /// Whether the type is signed (a signed minimum divided by -1 overflows).
    const SIGNED: bool;
    /// The smallest value (zero for an unsigned type).
    const MIN: Self;
    fn wrapping_add(self, other: Self) -> Self;
    fn wrapping_sub(self, other: Self) -> Self;
    fn wrapping_mul(self, other: Self) -> Self;
    /// Truncating quotient. `other` is nonzero and not -1 against the minimum.
    fn quotient(self, other: Self) -> Self;
    /// Truncating fmod (sign of the dividend). `other` is nonzero and not -1 against the minimum.
    fn fmod(self, other: Self) -> Self;
    /// Left shift by `count`, as ATen defines it (`lshift_kernel`): the count is a shift
    /// amount when it is non-negative and below the bit width, and every other count (a
    /// negative one included) gives 0.
    fn shift_left_by(self, count: Self) -> Self;
    /// Right shift by `count`, as ATen defines it (`rshift_kernel`): arithmetic for a signed
    /// type and logical for an unsigned one; a negative count or one at or above the bit
    /// width fills with the sign (0 or -1 for a signed type, 0 for an unsigned one).
    fn shift_right_by(self, count: Self) -> Self;
    /// The nearest `f32` (round to nearest, ties to even; infinity beyond the range).
    fn to_f32(self) -> f32;
    /// `value` saturated to this type's range.
    fn saturating_from(value: i128) -> Self;
}

macro_rules! int_elements {
    ($($ty:ty: $unsigned:ty, $wide:ty, $signed:expr;)*) => {$(
        impl IntElement for $ty {
            const ZERO: Self = 0;
            const ONE: Self = 1;
            const SIGNED: bool = $signed;
            const MIN: Self = <$ty>::MIN;
            #[inline(always)]
            fn wrapping_add(self, other: Self) -> Self {
                <$ty>::wrapping_add(self, other)
            }

            #[inline(always)]
            fn wrapping_sub(self, other: Self) -> Self {
                <$ty>::wrapping_sub(self, other)
            }

            #[inline(always)]
            fn wrapping_mul(self, other: Self) -> Self {
                <$ty>::wrapping_mul(self, other)
            }

            #[inline(always)]
            fn quotient(self, other: Self) -> Self {
                // 16-bit types divide in 32 bits: a 16-bit hardware divide is the slower one.
                <$wide>::wrapping_div(self as $wide, other as $wide) as $ty
            }

            #[inline(always)]
            fn fmod(self, other: Self) -> Self {
                <$wide>::wrapping_rem(self as $wide, other as $wide) as $ty
            }

            #[inline(always)]
            fn shift_left_by(self, count: Self) -> Self {
                // The count read as an unsigned number is below the width exactly when it is
                // a valid shift amount (a negative count wraps to a huge one).
                let count = count as $unsigned;
                if count < <$ty>::BITS as $unsigned {
                    <$ty>::wrapping_shl(self, count as u32)
                } else {
                    0
                }
            }

            #[inline(always)]
            fn shift_right_by(self, count: Self) -> Self {
                let count = count as $unsigned;
                if Self::SIGNED {
                    // Arithmetic: a count beyond the width fills with the sign, which is the
                    // shift by `BITS - 1`.
                    <$ty>::wrapping_shr(self, count.min(<$ty>::BITS as $unsigned - 1) as u32)
                } else if count < <$ty>::BITS as $unsigned {
                    <$ty>::wrapping_shr(self, count as u32)
                } else {
                    0
                }
            }

            #[inline(always)]
            fn to_f32(self) -> f32 {
                self as f32
            }

            #[inline(always)]
            fn saturating_from(value: i128) -> Self {
                if value < <$ty>::MIN as i128 {
                    <$ty>::MIN
                } else if value >= 0 && (value as u128) > <$ty>::MAX as u128 {
                    <$ty>::MAX
                } else {
                    value as $ty
                }
            }
        }
    )*};
}
int_elements!(
    u8: u8, u8, false;
    i8: u8, i8, true;
    u16: u16, u32, false;
    i16: u16, i32, true;
    u32: u32, u32, false;
    i32: u32, i32, true;
    u64: u64, u64, false;
    i64: u64, i64, true;
    u128: u128, u128, false;
    i128: u128, i128, true;
);
