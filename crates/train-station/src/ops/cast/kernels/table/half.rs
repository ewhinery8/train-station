//! Half conversion cells of the shared cast table.

use super::{Convert, Truth};
use crate::dtype::{Bf16, F16, Half};

macro_rules! integer_to_half {
    ($half:ty, $method:ident, $wide:ty; $($integer:ty),+) => {
        $(impl Convert<$half> for $integer {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($half, bool) {
                (<$half>::$method(self as $wide), false)
            }
        })+
    };
}

macro_rules! half_conversions {
    ($half:ty, $other:ty) => {
        integer_to_half!($half, unsigned, u128; u8, u16, u32, u64, u128);
        integer_to_half!($half, signed, i128; i8, i16, i32, i64, i128);
        impl Convert<$half> for f32 {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($half, bool) {
                (<$half>::narrow(self), false)
            }
        }

        impl Convert<$half> for f64 {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($half, bool) {
                (<$half>::narrow_f64(self), false)
            }
        }

        impl Convert<f32> for $half {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (f32, bool) {
                (self.widen(), false)
            }
        }

        impl Convert<f64> for $half {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (f64, bool) {
                (f64::from(self.widen()), false)
            }
        }

        impl Convert<$other> for $half {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($other, bool) {
                (<$other>::narrow(self.widen()), false)
            }
        }
    };
}

macro_rules! half_to_integer {
    ($half:ty; $($integer:ty),+) => {
        $(impl Convert<$integer> for $half {
            const FALLIBLE: [bool; 3] = <f32 as Convert<$integer>>::FALLIBLE;
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($integer, bool) {
                <f32 as Convert<$integer>>::convert::<MODE>(self.widen())
            }
        })+
    };
}
half_conversions!(F16, Bf16);
half_conversions!(Bf16, F16);
half_to_integer!(F16; Truth, u8, u16, u32, u64, u128, i8, i16, i32, i64, i128);
half_to_integer!(Bf16; Truth, u8, u16, u32, u64, u128, i8, i16, i32, i64, i128);
