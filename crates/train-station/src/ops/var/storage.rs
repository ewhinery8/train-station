//! Storage and arithmetic for moments: half widens on load and narrows once on publication.

use std::ops::{Div, Mul, Sub};

use crate::dtype::{Bf16, Element, F16};
use crate::layout::Layout;
use crate::ops::shared::canonical::{CanonicalFloat, LANES, LANES_F64, logical_offset};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lane_ops::{LaneElement, ScalarNan};

pub(super) trait MomentFloat:
    CanonicalFloat
    + LaneElement
    + ScalarNan
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + PartialEq
{
    const LANES: usize;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
}

impl MomentFloat for f32 {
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
}

impl MomentFloat for f64 {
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
}

pub(super) trait MomentStorage: Element {
    type Float: MomentFloat;
    fn expand(self) -> Self::Float;
    fn compress(value: Self::Float) -> Self;

    /// # Safety
    /// `pointer` addresses `L::WIDTH` initialized storage elements and the ISA is enabled.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn load<L: LaneOps<Elem = Self::Float>>(pointer: *const Self) -> L {
        let mut values = [Self::Float::ZERO; 16];
        for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            // SAFETY: the caller proves the complete vector lies in the row.
            *value = unsafe { pointer.add(lane).read_unaligned() }.expand();
        }

        // SAFETY: the local buffer covers every supported register width.
        unsafe { L::load(values.as_ptr()) }
    }
}

macro_rules! native_storage {
    ($element:ty) => {
        impl MomentStorage for $element {
            type Float = Self;

            #[inline(always)]
            fn expand(self) -> Self {
                self
            }

            #[inline(always)]
            fn compress(value: Self) -> Self {
                value
            }

            /// # Safety
            /// The caller proves the initialized vector and enabled ISA.
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            #[inline(always)]
            unsafe fn load<L: LaneOps<Elem = Self>>(pointer: *const Self) -> L {
                // SAFETY: the caller proves the initialized vector and enabled ISA.
                unsafe { L::load(pointer) }
            }
        }
    };
}

native_storage!(f32);
native_storage!(f64);

macro_rules! half_storage {
    ($element:ty) => {
        impl MomentStorage for $element {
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

half_storage!(F16);
half_storage!(Bf16);

#[inline]
pub(super) fn read_layout<E: MomentStorage>(
    pointer: *const u8,
    layout: &Layout,
    index: usize,
) -> E::Float {
    let offset = logical_offset(layout, index);
    // SAFETY: the caller's logical index belongs to the live typed layout.
    unsafe { pointer.add(offset).cast::<E>().read_unaligned() }.expand()
}

/// An output lease; each worker owns disjoint logical elements until the join.
#[derive(Clone, Copy, Debug)]
pub(super) struct MomentOutput(pub(super) *mut u8);

// SAFETY: the lease owner joins every worker before dropping or reading the allocation.
unsafe impl Send for MomentOutput {}
// SAFETY: callers assign disjoint output elements to workers.
unsafe impl Sync for MomentOutput {}

impl MomentOutput {
    #[inline]
    pub(super) fn store<E: MomentStorage>(self, index: usize, value: E::Float) {
        // SAFETY: the checked output covers this exclusive typed logical slot.
        unsafe {
            self.0
                .cast::<E>()
                .add(index)
                .write_unaligned(E::compress(value));
        }
    }
}
