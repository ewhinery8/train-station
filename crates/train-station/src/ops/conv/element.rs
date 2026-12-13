//! Storage conversion at the pack/store boundary, never between K panels.

use crate::dtype::{Bf16, F16, Half};
use crate::ops::matmul::GemmElement;

pub(super) trait Accumulator: GemmElement {
    fn is_finite(self) -> bool;
}

impl Accumulator for f32 {
    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Accumulator for f64 {
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

pub(super) trait Element: Copy + Send + Sync + 'static {
    type Accumulator: Copy + Send + Sync + 'static;
    const ZERO: Self::Accumulator;
    fn widen(self) -> Self::Accumulator;
    fn narrow(value: Self::Accumulator) -> Self;
}

macro_rules! real_element {
    ($scalar:ty) => {
        impl Element for $scalar {
            type Accumulator = Self;
            const ZERO: Self = 0.0;
            #[inline]
            fn widen(self) -> Self {
                self
            }
            #[inline]
            fn narrow(value: Self) -> Self {
                value
            }
        }
    };
}
real_element!(f32);
real_element!(f64);

macro_rules! half_element {
    ($storage:ty) => {
        impl Element for $storage {
            type Accumulator = f32;
            const ZERO: f32 = 0.0;
            #[inline]
            fn widen(self) -> f32 {
                <Self as Half>::widen(self)
            }
            #[inline]
            fn narrow(value: f32) -> Self {
                <Self as Half>::narrow(value)
            }
        }
    };
}
half_element!(F16);
half_element!(Bf16);

macro_rules! complex_element {
    ($scalar:ty) => {
        impl Element for $scalar {
            type Accumulator = Self;
            const ZERO: Self = Self::new(0.0, 0.0);
            #[inline]
            fn widen(self) -> Self {
                self
            }
            #[inline]
            fn narrow(value: Self) -> Self {
                value
            }
        }
    };
}
complex_element!(crate::C64);
complex_element!(crate::C128);
