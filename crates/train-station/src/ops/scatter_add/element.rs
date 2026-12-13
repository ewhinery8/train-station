//! One ordered addition at storage precision; integer arithmetic is modular.

use std::marker::PhantomData;

use crate::dtype::{Bool, C64, C128};
use crate::ops::shared::column_walk::Combine;

pub(super) trait Element: Copy {
    fn add(self, other: Self) -> Self;
}

macro_rules! integer {
    ($($element:ty),+ $(,)?) => {$(
        impl Element for $element {
            #[inline(always)]
            fn add(self, other: Self) -> Self { self.wrapping_add(other) }
        }
    )+};
}
integer!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

/// Bool addition is logical OR, as ATen's `scatter_add` on Bool (the sum narrows back to a flag).
impl Element for Bool {
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self::from_bool(self.to_bool() || other.to_bool())
    }
}

macro_rules! floating {
    ($($element:ty),+ $(,)?) => {$(
        impl Element for $element {
            #[inline(always)]
            fn add(self, other: Self) -> Self { self + other }
        }
    )+};
}
floating!(f32, f64, C64, C128);

pub(super) struct Add<E>(PhantomData<E>);

impl<E: Element> Combine for Add<E> {
    type Item = E;

    /// # Safety
    /// The source is initialized and the slot is initialized and exclusively owned.
    #[inline(always)]
    unsafe fn store(source: *const E, slot: *mut E) {
        // SAFETY: the column owner supplies valid unaligned elements.
        unsafe { slot.write_unaligned(slot.read_unaligned().add(source.read_unaligned())) };
    }
}
