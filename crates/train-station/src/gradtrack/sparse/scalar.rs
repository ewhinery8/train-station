//! Primal-dtype addition for sparse cotangents, including componentwise complex zeros.
//!
//! This extends dtype admission without changing the owner-local normalization schedule.
//! Dispatch remains outside the element loop; no checkout, copy, or synchronization is added.
//! Each add reads two encodings and writes one (3 * dtype width logical bytes, arithmetic).
//! Half formats retain their existing F32 add and per-contribution narrowing. B1–B5 own timing.

use crate::dtype::{Bf16, C64, C128, Element, F16, F32Storage};
use crate::ops::shared::lane_ops::canonical_add;

pub(super) trait ItemScalar: Element {
    const ZERO: Self;

    fn plus(self, other: Self) -> Self;
}

/// The add kernel's sum: a NaN result is the first NaN of `(self, other)`, quieted, or the
/// default NaN. The bare `+` leaves that choice to the compiler, which may swap the operands.
/// The finite path adds one compare and one branch.
macro_rules! float_scalar {
    ($element:ty) => {
        impl ItemScalar for $element {
            const ZERO: Self = 0.0;

            #[inline]
            fn plus(self, other: Self) -> Self {
                canonical_add(self, other)
            }
        }
    };
}

float_scalar!(f32);
float_scalar!(f64);

macro_rules! complex_scalar {
    ($element:ty) => {
        impl ItemScalar for $element {
            const ZERO: Self = <$element>::new(0.0, 0.0);

            #[inline]
            fn plus(self, other: Self) -> Self {
                self + other
            }
        }
    };
}

complex_scalar!(C64);
complex_scalar!(C128);

macro_rules! half_scalar {
    ($element:ty) => {
        impl ItemScalar for $element {
            const ZERO: Self = Self(0);

            #[inline]
            fn plus(self, other: Self) -> Self {
                Self::compress(self.expand().plus(other.expand()))
            }
        }
    };
}

half_scalar!(F16);
half_scalar!(Bf16);
