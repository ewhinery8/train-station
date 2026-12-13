//! Half storage adapters around the existing F32 register/body implementations.

use std::marker::PhantomData;

use crate::dtype::{Bf16, F16, Half};
use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
pub(crate) struct HalfLanes<H, L>(L, PhantomData<H>);
macro_rules! element {
    ($half:ty, $two:expr) => {
        impl LaneElement for $half {
            const BYTES: usize = 2;
            const TWO: Self = Self($two);
            type Scalar = HalfLanes<Self, F32x1>;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            type Sse = HalfLanes<Self, F32x4>;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            type Avx2 = HalfLanes<Self, F32x8>;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            type Avx512 = HalfLanes<Self, F32x16>;
        }
    };
}
element!(F16, 0x4000);
element!(Bf16, 0x4000);
impl<H: Half + LaneElement, L: Lanes> LaneOps for HalfLanes<H, L> {
    type Elem = H;
    type Mask = L::Mask;
    const WIDTH: usize = L::WIDTH;
    /// # Safety
    /// `pointer` addresses `WIDTH` initialized half elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(pointer: *const H) -> Self {
        // SAFETY: caller proved WIDTH initialized half elements.
        unsafe { Self::load_masked(pointer, L::Mask::first_n(L::WIDTH)) }
    }

    /// # Safety
    /// `pointer` addresses `WIDTH` exclusive half element slots.
    #[inline(always)]
    unsafe fn store(self, pointer: *mut H) {
        // SAFETY: caller proved WIDTH exclusive half slots.
        unsafe { self.store_masked(pointer, L::Mask::first_n(L::WIDTH)) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized half elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(pointer: *const H, mask: L::Mask) -> Self {
        let mut active = [0.0f32; 16];
        let mut values = [0.0f32; 16];

        // SAFETY: every F32 register has at most sixteen lanes; arrays cover the register.
        unsafe {
            L::select(mask, L::splat(1.0), L::splat(0.0)).store(active.as_mut_ptr());
        }

        for index in 0..L::WIDTH {
            if active[index] != 0.0 {
                // SAFETY: only active lanes are read; caller proved these initialized.
                values[index] = unsafe { pointer.add(index).read_unaligned() }.widen();
            }
        }

        // SAFETY: array has WIDTH initialized lanes; no whole-input conversion allocation.
        Self(unsafe { L::load(values.as_ptr()) }, PhantomData)
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive half element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, pointer: *mut H, mask: L::Mask) {
        let mut active = [0.0f32; 16];
        let mut values = [0.0f32; 16];

        // SAFETY: fixed arrays cover each register.
        unsafe {
            L::select(mask, L::splat(1.0), L::splat(0.0)).store(active.as_mut_ptr());
            self.0.store(values.as_mut_ptr());
        }

        for index in 0..L::WIDTH {
            if active[index] != 0.0 {
                // SAFETY: only the caller's exclusive active slots are written.
                unsafe {
                    pointer.add(index).write_unaligned(H::narrow(values[index]));
                }
            }
        }
    }

    #[inline(always)]
    fn splat(value: H) -> Self {
        Self(L::splat(value.widen()), PhantomData)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0.add(rhs.0), PhantomData)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.sub(rhs.0), PhantomData)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0.mul(rhs.0), PhantomData)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0.div(rhs.0), PhantomData)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.neg(), PhantomData)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs(), PhantomData)
    }

    #[inline(always)]
    fn trunc_toward_zero(self) -> Self {
        Self(Lanes::trunc(self.0), PhantomData)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> L::Mask {
        self.0.cmpeq(rhs.0)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> L::Mask {
        self.0.cmpne(rhs.0)
    }

    #[inline(always)]
    fn select(mask: L::Mask, first: Self, second: Self) -> Self {
        Self(L::select(mask, first.0, second.0), PhantomData)
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        Self(self.0.or_u32(0x00400000), PhantomData)
    }

    #[inline(always)]
    fn default_nan() -> Self {
        Self(L::splat(f32::from_bits(0xffc00000)), PhantomData)
    }

    #[inline(always)]
    fn run_binary<B: BinaryBody>(body: B, left: Self, right: Self) -> Self {
        Self(body.apply_half::<H, L>(left.0, right.0), PhantomData)
    }

    #[inline(always)]
    fn run_unary<B: UnaryBody>(body: B, input: Self) -> Self {
        Self(body.apply_half::<H, L>(input.0), PhantomData)
    }

    #[inline(always)]
    fn run_unary_pair<B: UnaryBody>(body: B, left: Self, right: Self) -> (Self, Self) {
        let (first, second) = body.apply_half_pair::<H, L>(left.0, right.0);
        (Self(first, PhantomData), Self(second, PhantomData))
    }

    #[inline(always)]
    fn run_ternary<B: TernaryBody>(body: B, seed: Self, left: Self, right: Self) -> Self {
        Self(
            body.apply_half::<H, L>(seed.0, left.0, right.0),
            PhantomData,
        )
    }
}

/// Preserve an IEEE half operation boundary inside a composed register body.
#[inline(always)]
pub(crate) fn round_lanes<H: Half, L: Lanes>(value: L) -> L {
    let mut values = [0.0f32; 16];

    // SAFETY: every register is at most sixteen F32 lanes; local initialized array covers it.
    unsafe {
        value.store(values.as_mut_ptr());
    }

    for lane in &mut values[..L::WIDTH] {
        *lane = H::narrow(*lane).widen();
    }

    // SAFETY: the array contains WIDTH initialized F32 lanes.
    unsafe { L::load(values.as_ptr()) }
}
