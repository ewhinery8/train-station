//! Complex cast cells. Explicit casts to real/integer drop the imaginary component;
//! Bool tests both components. Floating component conversions round once.

use super::{Convert, Truth};
use crate::dtype::{Bf16, C64, C128, F16};

macro_rules! into_complex {
    ($($source:ty),*) => {$(
        impl Convert<C64> for $source {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (C64, bool) {
                (C64::new(<Self as Convert<f32>>::convert::<MODE>(self).0, 0.0), false)
            }
        }

        impl Convert<C128> for $source {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (C128, bool) {
                (C128::new(<Self as Convert<f64>>::convert::<MODE>(self).0, 0.0), false)
            }
        }
    )*};
}
// f32/f64 diagonal conversion is not present in the ordinary table.
impl Convert<f32> for f32 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (Self, bool) {
        (self, false)
    }
}

impl Convert<f64> for f64 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (Self, bool) {
        (self, false)
    }
}

impl Convert<f64> for f32 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (f64, bool) {
        (f64::from(self), false)
    }
}

impl Convert<f32> for f64 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (f32, bool) {
        (self as f32, false)
    }
}
into_complex!(
    u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, f32, f64, F16, Bf16
);

macro_rules! out_of_complex {
    ($source:ident, $real:ty; $($target:ty),*) => {$(
        impl Convert<$target> for $source {
            const FALLIBLE: [bool; 3] = <$real as Convert<$target>>::FALLIBLE;
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($target, bool) {
                self.re.convert::<MODE>()
            }
        }
    )*};
}
out_of_complex!(C64, f32; u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, f32, f64, F16, Bf16);
out_of_complex!(C128, f64; u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, f32, f64, F16, Bf16);
macro_rules! truth {
    ($source:ident) => {
        impl Convert<Truth> for $source {
            const FALLIBLE: [bool; 3] = [true, false, false];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (Truth, bool) {
                (
                    Truth(u8::from(self.re != 0.0 || self.im != 0.0)),
                    MODE == super::EXACT && !(self.im == 0.0 && (self.re == 0.0 || self.re == 1.0)),
                )
            }
        }
    };
}
truth!(C64);
truth!(C128);
impl Convert<C128> for C64 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (C128, bool) {
        (C128::new(f64::from(self.re), f64::from(self.im)), false)
    }
}

impl Convert<C64> for C128 {
    const FALLIBLE: [bool; 3] = [false; 3];
    #[inline(always)]
    fn convert<const MODE: u8>(self) -> (C64, bool) {
        (C64::new(self.re as f32, self.im as f32), false)
    }
}
