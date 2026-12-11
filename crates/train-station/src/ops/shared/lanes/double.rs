//! Scalar F64 lane and the boolean mask of a one-lane register.

use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{
    CompareLanes, DEFAULT_NAN_F64, LaneOps, QUIET_NAN_BIT_F64, f64_body_hooks,
};
use crate::ops::shared::lanes::{F64x1, LaneMask, WideLanes, trunc_wide};

/// A one-lane register's compare result is one boolean.
impl LaneMask for bool {
    #[cfg(any(test, target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn none() -> Self {
        false
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        count > 0
    }

    #[inline(always)]
    fn any(self) -> bool {
        self
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        self & other
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        self | other
    }
}

impl LaneOps for F64x1 {
    type Elem = f64;
    type Mask = bool;
    const WIDTH: usize = 1;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(ptr: *const f64) -> Self {
        // SAFETY: one initialized f64, alignment not required.
        unsafe { Self(ptr.read_unaligned()) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f64) {
        // SAFETY: one exclusive f64 slot, alignment not required.
        unsafe { ptr.write_unaligned(self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f64, mask: bool) -> Self {
        if mask {
            // SAFETY: the active lane is an initialized f64.
            unsafe { Self::load(ptr) }
        } else {
            Self(0.0)
        }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f64, mask: bool) {
        if mask {
            // SAFETY: the active lane is an exclusive f64 slot.
            unsafe { self.store(ptr) }
        }
    }

    #[inline(always)]
    fn splat(value: f64) -> Self {
        <Self as WideLanes>::splat(value)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        <Self as WideLanes>::add(self, rhs)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        <Self as WideLanes>::sub(self, rhs)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        <Self as WideLanes>::mul(self, rhs)
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        <Self as WideLanes>::div(self, rhs)
    }

    #[inline(always)]
    fn neg(self) -> Self {
        <Self as WideLanes>::neg(self)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        <Self as WideLanes>::abs(self)
    }

    #[inline(always)]
    fn trunc_toward_zero(self) -> Self {
        trunc_wide(self)
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> bool {
        self.0 == rhs.0
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> bool {
        self.0 != rhs.0
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        Self(f64::from_bits(self.0.to_bits() | QUIET_NAN_BIT_F64))
    }

    #[inline(always)]
    fn default_nan() -> Self {
        Self(f64::from_bits(DEFAULT_NAN_F64))
    }
    f64_body_hooks!();
}

impl CompareLanes for F64x1 {
    #[inline(always)]
    fn cmplt(self, rhs: Self) -> bool {
        <Self as WideLanes>::cmplt(self, rhs)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> bool {
        <Self as WideLanes>::cmple(self, rhs)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> bool {
        <Self as WideLanes>::cmpgt(self, rhs)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> bool {
        <Self as WideLanes>::cmpge(self, rhs)
    }

    /// # Safety
    /// `out` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: bool, out: *mut u8) {
        // SAFETY: one exclusive output byte.
        unsafe { out.write(u8::from(mask)) }
    }
}
