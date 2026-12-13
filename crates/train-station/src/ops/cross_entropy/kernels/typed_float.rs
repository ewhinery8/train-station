//! Storage conversion at the live load/store boundary; statistics retain accumulator precision.

use std::ops::{Div, Mul, Neg, Sub};

use crate::dtype::{Bf16, Element, F16};
use crate::ops::layer_norm::vector::VectorFloat;
use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
use crate::ops::shared::lanes::{F32x1, F64x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::math::exp_f64::exp_f64;
use crate::ops::shared::simd::Isa;

macro_rules! packed_statistics {
    () => {
        #[inline]
        unsafe fn statistics(
            pointer: *const Self,
            count: usize,
            isa: Option<Isa>,
        ) -> (Self::Float, Self::Float) {
            // SAFETY: the row driver proves the packed initialized span and ISA.
            unsafe { crate::ops::softmax::packed_statistics::<Self>(isa, pointer, count) }
        }
    };
}

pub(in crate::ops::cross_entropy) trait Float:
    Element
    + Into<f64>
    + CanonicalFloat
    + VectorFloat
    + PartialOrd
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const LANES: usize;
    const BLOCK: usize;
    const NEG_INFINITY: Self;
    const NAN: Self;
    fn from_f64(value: f64) -> Self;
    #[inline]
    fn to_f64(self) -> f64 {
        self.into()
    }
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn ln(self) -> Self;
    fn exp(self) -> Self;
}

macro_rules! float {
    ($float:ty, $lanes:expr, $block:expr, $value:ident, $convert:expr, $exponential:expr) => {
        impl Float for $float {
            const LANES: usize = $lanes;
            const BLOCK: usize = $block;
            const NEG_INFINITY: Self = Self::NEG_INFINITY;
            const NAN: Self = Self::NAN;
            #[inline]
            fn from_f64($value: f64) -> Self {
                $convert
            }
            #[inline]
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            #[inline]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            #[inline]
            fn ln(self) -> Self {
                self.ln()
            }
            #[inline]
            fn exp(self) -> Self {
                let $value = self;
                $exponential
            }
        }
    };
}
float!(f32, 64, 1024, value, value as f32, {
    let mut output = 0.0;
    // SAFETY: the scalar register stores to one exclusive F32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut output) };
    output
});
float!(f64, 32, 512, value, value, exp_f64(F64x1(value)).0);

pub(in crate::ops::cross_entropy) trait Storage: Element {
    type Float: Float;
    fn widen(self) -> Self::Float;
    fn narrow(value: Self::Float) -> Self;
    /// # Safety
    /// The pointer covers `count` initialized packed elements and the host supports `isa`.
    unsafe fn statistics(
        pointer: *const Self,
        count: usize,
        isa: Option<Isa>,
    ) -> (Self::Float, Self::Float);
}

// F32 reaches the typed rows only for weights, Byte targets and probability targets; its
// class-index losses keep the packed row kernels.
impl Storage for f32 {
    type Float = f32;
    packed_statistics!();
    #[inline]
    fn widen(self) -> f32 {
        self
    }
    #[inline]
    fn narrow(value: f32) -> Self {
        value
    }
}

impl Storage for f64 {
    type Float = f64;
    packed_statistics!();
    #[inline]
    fn widen(self) -> f64 {
        self
    }
    #[inline]
    fn narrow(value: f64) -> Self {
        value
    }
}
macro_rules! half {
    ($storage:ty) => {
        impl Storage for $storage {
            type Float = f32;
            packed_statistics!();
            #[inline]
            fn widen(self) -> f32 {
                self.to_f32()
            }
            #[inline]
            fn narrow(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
    };
}
half!(F16);
half!(Bf16);

pub(in crate::ops::cross_entropy) fn sum<F: Float>(count: usize, load: impl Fn(usize) -> F) -> F {
    sum_mapped::<F, F>(count, load)
}

pub(in crate::ops::cross_entropy) fn sum_mapped<F: Float, T: CanonicalFloat>(
    count: usize,
    load: impl Fn(usize) -> T,
) -> T {
    reduce_blocks((0, count.div_ceil(F::BLOCK)), |block| {
        let start = block * F::BLOCK;
        let mut lanes = [T::ZERO; 64];
        for index in start..count.min(start + F::BLOCK) {
            let lane = (index - start) % F::LANES;
            lanes[lane] = lanes[lane] + load(index);
        }

        let mut width = F::LANES / 2;
        while width > 0 {
            for lane in 0..width {
                lanes[lane] = lanes[lane] + lanes[lane + width];
            }
            width /= 2;
        }

        lanes[0]
    })
}

#[derive(Clone, Copy)]
pub(in crate::ops::cross_entropy) struct Output<T>(*mut T);
// SAFETY: the caller retains the exclusive output allocation through joined row work.
unsafe impl<T: Send> Send for Output<T> {}
// SAFETY: row owners write disjoint slots, with reads only after join.
unsafe impl<T: Sync> Sync for Output<T> {}
impl<T: Copy> Output<T> {
    #[inline]
    pub(in crate::ops::cross_entropy) const fn new(pointer: *mut u8) -> Self {
        Self(pointer.cast())
    }
    #[inline]
    pub(in crate::ops::cross_entropy) fn store(self, index: usize, value: T) {
        // SAFETY: row binding proves this slot belongs to the caller's exclusive output span.
        unsafe { self.0.add(index).write(value) };
    }
    /// Slot `index`, for a body that writes a whole run of slots.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub(in crate::ops::cross_entropy) fn pointer_at(self, index: usize) -> *mut T {
        self.0.wrapping_add(index)
    }
    #[inline]
    pub(in crate::ops::cross_entropy) fn get(self, index: usize) -> T {
        // SAFETY: all writers have joined and this slot has been initialized.
        unsafe { self.0.add(index).read() }
    }
}
