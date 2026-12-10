//! Storage conversion and arithmetic precision for vector norms.

use std::ops::{Div, Mul, Sub};

use crate::dtype::{Bf16, Element, F16};
use crate::ops::shared::canonical::{BLOCK, BLOCK_F64, CanonicalFloat, LANES, LANES_F64};
use crate::ops::shared::lane_ops::{LaneElement, ScalarNan};

pub(crate) trait NormFloat:
    CanonicalFloat
    + LaneElement
    + ScalarNan
    + PartialOrd
    + Mul<Output = Self>
    + Div<Output = Self>
    + Sub<Output = Self>
{
    const ONE: Self;
    const INFINITY: Self;
    const NAN: Self;
    const BLOCK: usize;
    const LANES: usize;

    fn order(value: f32) -> Self;
    fn count(value: usize) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn pow(self, power: Self) -> Self;
    fn is_nan(self) -> bool;

    #[inline]
    fn sign_zero(self) -> Self {
        if self > Self::ZERO {
            Self::ONE
        } else if self < Self::ZERO {
            Self::ZERO - Self::ONE
        } else {
            Self::ZERO
        }
    }
}

macro_rules! norm_float {
    ($float:ty, $block:ident, $lanes:ident, $convert:path) => {
        impl NormFloat for $float {
            const ONE: Self = 1.0;
            const INFINITY: Self = Self::INFINITY;
            const NAN: Self = Self::NAN;
            const BLOCK: usize = $block;
            const LANES: usize = $lanes;

            #[inline(always)]
            fn order(value: f32) -> Self {
                $convert(value)
            }

            #[inline(always)]
            fn count(value: usize) -> Self {
                value as Self
            }

            #[inline(always)]
            fn abs(self) -> Self {
                self.abs()
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                self.sqrt()
            }

            #[inline(always)]
            fn pow(self, power: Self) -> Self {
                self.powf(power)
            }

            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
        }
    };
}

norm_float!(f32, BLOCK, LANES, std::convert::identity);
norm_float!(f64, BLOCK_F64, LANES_F64, f64::from);

pub(super) trait NormStorage: Element {
    type Accumulator: NormFloat;

    fn widen(self) -> Self::Accumulator;
    fn narrow(value: Self::Accumulator) -> Self;
}

macro_rules! native_storage {
    ($float:ty) => {
        impl NormStorage for $float {
            type Accumulator = Self;

            #[inline(always)]
            fn widen(self) -> Self {
                self
            }

            #[inline(always)]
            fn narrow(value: Self) -> Self {
                value
            }
        }
    };
}

native_storage!(f32);
native_storage!(f64);

macro_rules! half_storage {
    ($half:ty) => {
        impl NormStorage for $half {
            type Accumulator = f32;

            #[inline(always)]
            fn widen(self) -> f32 {
                self.to_f32()
            }

            #[inline(always)]
            fn narrow(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
    };
}

half_storage!(F16);
half_storage!(Bf16);
