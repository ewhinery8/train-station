//! Primal-dtype addition for sparse cotangents, including componentwise complex zeros.
//!
//! This extends dtype admission without changing the owner-local normalization schedule.
//! Dispatch remains outside the element loop; no checkout, copy, or synchronization is added.
//! Each add reads two encodings and writes one (3 * dtype width logical bytes, arithmetic).
//! Half formats retain their existing F32 add and per-contribution narrowing. B1–B5 own timing.

use crate::dtype::{Bf16, C64, C128, Element, F16, F32Storage};

pub(super) trait ItemScalar: Element {
    const ZERO: Self;

    fn plus(self, other: Self) -> Self;
}

macro_rules! native_scalar {
    ($element:ty, $zero:expr) => {
        impl ItemScalar for $element {
            const ZERO: Self = $zero;

            #[inline]
            fn plus(self, other: Self) -> Self {
                self + other
            }
        }
    };
}

native_scalar!(f32, 0.0);
native_scalar!(f64, 0.0);
native_scalar!(C64, C64::new(0.0, 0.0));
native_scalar!(C128, C128::new(0.0, 0.0));

macro_rules! half_scalar {
    ($element:ty) => {
        impl ItemScalar for $element {
            const ZERO: Self = Self(0);

            #[inline]
            fn plus(self, other: Self) -> Self {
                Self::compress(self.expand() + other.expand())
            }
        }
    };
}

half_scalar!(F16);
half_scalar!(Bf16);
