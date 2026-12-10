//! Storage and accumulation precision of indexed-read gradients.

use std::ops::Add;

use crate::dtype::{Bf16, C64, C128, Element, F16};

pub(super) trait SumElement: Element {
    type Accumulator: Copy + Default + Add<Output = Self::Accumulator>;
    const WIDEN: bool;
    fn widen(self) -> Self::Accumulator;
    fn narrow(value: Self::Accumulator) -> Self;
}

macro_rules! native {
    ($($element:ty),+ $(,)?) => {$(
        impl SumElement for $element {
            type Accumulator = Self;
            const WIDEN: bool = false;
            #[inline(always)]
            fn widen(self) -> Self { self }
            #[inline(always)]
            fn narrow(value: Self) -> Self { value }
        }
    )+};
}

native!(f32, f64, C64, C128);

macro_rules! half {
    ($($element:ty),+ $(,)?) => {$(
        impl SumElement for $element {
            type Accumulator = f32;
            const WIDEN: bool = true;
            #[inline(always)]
            fn widen(self) -> f32 { self.to_f32() }
            #[inline(always)]
            fn narrow(value: f32) -> Self { Self::from_f32(value) }
        }
    )+};
}

half!(F16, Bf16);
