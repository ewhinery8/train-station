//! Conversion mode and the packed invocation attribute of the numeric cast.

use crate::dtype::NumericKind;

/// How [`Tensor::cast_with`](crate::Tensor::cast_with) treats a value the target dtype cannot hold.
///
/// Conversions to a floating dtype and from Bool are defined for every value and ignore the mode
/// (integers round to nearest even; only `u128` can overflow, to infinity).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum CastMode {
    /// A float to an integer must be integral and in range; an integer must be representable;
    /// a value converted to Bool must be 0 or 1. Anything else is an execution error.
    #[default]
    Exact,
    /// A float to an integer drops the fraction toward zero (the result must be in range; NaN and
    /// infinities are errors). An integer to a narrower integer keeps its low bits. A value
    /// converted to Bool is `value != 0` (NaN is true).
    Truncate,
    /// A float to an integer clamps to the integer's range (NaN is 0); an integer clamps to the
    /// target's range. A value converted to Bool is `value != 0`. Never fails.
    Saturate,
}

/// Options of [`Tensor::cast_with`](crate::Tensor::cast_with).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CastOptions {
    /// Conversion and out-of-range behavior; defaults to exact conversion.
    pub mode: CastMode,
}

impl CastMode {
    #[inline]
    pub(crate) const fn from_ordinal(ordinal: u8) -> Option<Self> {
        match ordinal {
            0 => Some(Self::Exact),
            1 => Some(Self::Truncate),
            2 => Some(Self::Saturate),
            _ => None,
        }
    }
}

/// Target kind and mode of one numeric cast, packed into the operation's `usize` attribute
/// (`mode << 8 | target ordinal`) so a call stores it inline.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CastPlan {
    pub target: NumericKind,
    pub mode: CastMode,
}

impl CastPlan {
    #[inline]
    pub(crate) const fn pack(self) -> usize {
        (self.mode as usize) << 8 | self.target as usize
    }

    /// The plan [`Self::pack`] produced; the attribute is never built any other way.
    #[inline]
    pub(crate) const fn unpack(word: usize) -> Self {
        let (Some(target), Some(mode)) = (
            NumericKind::from_ordinal(word as u8),
            CastMode::from_ordinal((word >> 8) as u8),
        ) else {
            panic!("cast plan attribute is packed by CastPlan::pack");
        };
        Self { target, mode }
    }
}
