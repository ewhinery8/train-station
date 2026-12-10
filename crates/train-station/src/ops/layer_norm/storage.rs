//! Typed normalization arithmetic and canonical row sums.

use std::ops::{Div, Mul, Sub};

use crate::dtype::{Bf16, Element, F16};
use crate::ops::layer_norm::vector::VectorFloat;
use crate::ops::shared::canonical::{CanonicalFloat, LANES, LANES_F64, reduce_blocks};

pub(super) trait Float:
    CanonicalFloat
    + VectorFloat
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + PartialEq
    + Sync
{
    const LANES: usize;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn is_nan(self) -> bool;
}

impl Float for f32 {
    const LANES: usize = LANES;

    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

impl Float for f64 {
    const LANES: usize = LANES_F64;

    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
}

pub(super) trait Storage: Element {
    type Float: Float;
    fn expand(self) -> Self::Float;
    fn compress(value: Self::Float) -> Self;
}

macro_rules! native {
    ($element:ty) => {
        impl Storage for $element {
            type Float = Self;

            #[inline(always)]
            fn expand(self) -> Self {
                self
            }

            #[inline(always)]
            fn compress(value: Self) -> Self {
                value
            }
        }
    };
}

native!(f32);
native!(f64);

macro_rules! half {
    ($element:ty) => {
        impl Storage for $element {
            type Float = f32;

            #[inline(always)]
            fn expand(self) -> f32 {
                self.to_f32()
            }

            #[inline(always)]
            fn compress(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
    };
}

half!(F16);
half!(Bf16);

/// The fixed lane assignment and blocked tree do not depend on worker count.
#[inline]
pub(super) fn sum<T: CanonicalFloat>(
    count: usize,
    lanes: usize,
    mut load: impl FnMut(usize) -> T,
) -> T {
    let block_size = 16 * lanes;
    reduce_blocks((0, count.div_ceil(block_size)), |block| {
        let mut partials = [T::ZERO; LANES];
        let start = block * block_size;

        for index in start..count.min(start + block_size) {
            let lane = (index - start) % lanes;
            partials[lane] = partials[lane] + load(index);
        }

        let mut width = lanes / 2;
        while width > 0 {
            for lane in 0..width {
                partials[lane] = partials[lane] + partials[lane + width];
            }
            width /= 2;
        }

        partials[0]
    })
}

/// Exclusive dense output, retained through the joined row tasks.
#[derive(Clone, Copy, Debug)]
pub(super) struct Output(pub(super) *mut u8);

// SAFETY: the allocation owner joins all row tasks before publication or retirement.
unsafe impl Send for Output {}
// SAFETY: each task receives disjoint output elements.
unsafe impl Sync for Output {}

impl Output {
    #[inline]
    pub(super) fn store<E: Storage>(self, index: usize, value: E::Float) {
        let value = if value.is_nan() {
            E::Float::from_f64(f64::NAN)
        } else {
            value
        };

        // SAFETY: the checked dense output contains this task's exclusive typed slot.
        unsafe { self.0.cast::<E>().add(index).write(E::compress(value)) };
    }

    #[inline]
    pub(super) fn statistics(self, row: usize, [mean, inverse]: [f64; 2]) {
        // SAFETY: inference allocated two exclusive F64 elements per statistics row.
        unsafe {
            self.0.cast::<f64>().add(2 * row).write(mean);
            self.0.cast::<f64>().add(2 * row + 1).write(inverse);
        }
    }
}
