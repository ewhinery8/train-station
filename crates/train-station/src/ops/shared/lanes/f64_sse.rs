//! SSE2 two-lane F64 register as an element-generic [`LaneOps`] type.

use crate::ops::shared::arch;

use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{
    CompareLanes, DEFAULT_NAN_F64, LaneOps, QUIET_NAN_BIT_F64, f64_body_hooks, store_bits_as_bools,
};
use crate::ops::shared::lanes::{LaneMask, WideLanes, trunc_wide};

/// Two f64 lanes: one half of an [`F32x4`](crate::ops::shared::lanes::F32x4).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x2(pub(crate) arch::__m128d);
/// Compare result of [`F64x2`]: all ones per true lane.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x2Mask(pub(crate) arch::__m128d);
impl LaneMask for F64x2Mask {
    #[inline(always)]
    fn none() -> Self {
        // SAFETY: SSE2 zero register.
        unsafe { Self(arch::_mm_setzero_pd()) }
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        // SAFETY: SSE2 integer constants reinterpreted as a lane mask.
        unsafe {
            let first = if count > 0 { -1 } else { 0 };
            let second = if count > 1 { -1 } else { 0 };
            Self(arch::_mm_castsi128_pd(arch::_mm_set_epi64x(second, first)))
        }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: SSE2 movemask reads only this register.
        unsafe { arch::_mm_movemask_pd(self.0) != 0 }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        // SAFETY: SSE2 bitwise and on registers.
        unsafe { Self(arch::_mm_and_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        // SAFETY: SSE2 bitwise or on registers.
        unsafe { Self(arch::_mm_or_pd(self.0, other.0)) }
    }
}

impl LaneOps for F64x2 {
    type Elem = f64;
    type Mask = F64x2Mask;
    const WIDTH: usize = 2;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(ptr: *const f64) -> Self {
        // SAFETY: two initialized f64 values, alignment not required.
        unsafe { Self(arch::_mm_loadu_pd(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f64) {
        // SAFETY: two exclusive f64 slots, alignment not required.
        unsafe { arch::_mm_storeu_pd(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f64, mask: F64x2Mask) -> Self {
        // SSE2 has no maskload: gather the active lanes through a scalar array.
        // SAFETY: the movemask reads only this register.
        let bits = unsafe { arch::_mm_movemask_pd(mask.0) } as u32;
        let mut lanes = [0f64; 2];
        let mut lane = 0;

        while lane < 2 {
            if bits & (1 << lane) != 0 {
                // SAFETY: an active lane is an initialized f64.
                lanes[lane] = unsafe { ptr.add(lane).read_unaligned() };
            }
            lane += 1;
        }

        // SAFETY: two initialized f64 values.
        unsafe { Self(arch::_mm_loadu_pd(lanes.as_ptr())) }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f64, mask: F64x2Mask) {
        // SAFETY: the movemask reads only this register.
        let bits = unsafe { arch::_mm_movemask_pd(mask.0) } as u32;

        let mut lanes = [0f64; 2];
        // SAFETY: two exclusive f64 slots of the local array.
        unsafe { arch::_mm_storeu_pd(lanes.as_mut_ptr(), self.0) };

        let mut lane = 0;
        while lane < 2 {
            if bits & (1 << lane) != 0 {
                // SAFETY: an active lane is an exclusive f64 slot.
                unsafe { ptr.add(lane).write_unaligned(lanes[lane]) };
            }
            lane += 1;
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
    fn cmpeq(self, rhs: Self) -> F64x2Mask {
        <Self as WideLanes>::cmpeq(self, rhs)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 unordered not-equal compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmpneq_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn select(mask: F64x2Mask, if_true: Self, if_false: Self) -> Self {
        <Self as WideLanes>::select(mask, if_true, if_false)
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        // SAFETY: SSE2 bitwise or with the splatted quiet bit.
        unsafe {
            Self(arch::_mm_or_pd(
                self.0,
                arch::_mm_castsi128_pd(arch::_mm_set1_epi64x(QUIET_NAN_BIT_F64 as i64)),
            ))
        }
    }

    #[inline(always)]
    fn default_nan() -> Self {
        <Self as WideLanes>::splat(f64::from_bits(DEFAULT_NAN_F64))
    }
    f64_body_hooks!();
}

impl CompareLanes for F64x2 {
    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x2Mask {
        <Self as WideLanes>::cmplt(self, rhs)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x2Mask {
        <Self as WideLanes>::cmple(self, rhs)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x2Mask {
        <Self as WideLanes>::cmpgt(self, rhs)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x2Mask {
        <Self as WideLanes>::cmpge(self, rhs)
    }

    /// # Safety
    /// `out` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: F64x2Mask, out: *mut u8) {
        // SAFETY: the movemask reads only this register; 2 exclusive output bytes.
        unsafe { store_bits_as_bools::<2>(arch::_mm_movemask_pd(mask.0) as u32, out) }
    }
}

impl WideLanes for F64x2 {
    type Mask = F64x2Mask;
    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: SSE2 broadcast into a register.
        unsafe { Self(arch::_mm_set1_pd(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: SSE2 arithmetic on registers.
        unsafe { Self(arch::_mm_add_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: SSE2 arithmetic on registers.
        unsafe { Self(arch::_mm_sub_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: SSE2 arithmetic on registers.
        unsafe { Self(arch::_mm_mul_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: SSE2 arithmetic on registers.
        unsafe { Self(arch::_mm_div_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: SSE2 bitwise op on registers.
        unsafe { Self(arch::_mm_andnot_pd(arch::_mm_set1_pd(-0.0), self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: SSE2 bitwise op on registers.
        unsafe { Self(arch::_mm_xor_pd(self.0, arch::_mm_set1_pd(-0.0))) }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmpeq_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmplt_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmple_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmpgt_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x2Mask {
        // SAFETY: SSE2 compare on registers.
        unsafe { F64x2Mask(arch::_mm_cmpge_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn select(mask: F64x2Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: SSE2 bitwise blend on registers (no `blendvpd` before SSE4.1).
        unsafe {
            Self(arch::_mm_or_pd(
                arch::_mm_and_pd(mask.0, if_true.0),
                arch::_mm_andnot_pd(mask.0, if_false.0),
            ))
        }
    }

    #[inline(always)]
    fn shl52_bits(self) -> Self {
        // SAFETY: SSE2 integer shift on a register.
        unsafe {
            Self(arch::_mm_castsi128_pd(arch::_mm_slli_epi64(
                arch::_mm_castpd_si128(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn add_bits(self, rhs: Self) -> Self {
        // SAFETY: SSE2 integer add on registers.
        unsafe {
            Self(arch::_mm_castsi128_pd(arch::_mm_add_epi64(
                arch::_mm_castpd_si128(self.0),
                arch::_mm_castpd_si128(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr52_bits(self) -> Self {
        // SAFETY: SSE2 integer shift on a register.
        unsafe {
            Self(arch::_mm_castsi128_pd(arch::_mm_srli_epi64(
                arch::_mm_castpd_si128(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn and_bits(self, rhs: Self) -> Self {
        // SAFETY: SSE2 integer AND on registers.
        unsafe {
            Self(arch::_mm_castsi128_pd(arch::_mm_and_si128(
                arch::_mm_castpd_si128(self.0),
                arch::_mm_castpd_si128(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: SSE2 square root on a register.
        unsafe { Self(arch::_mm_sqrt_pd(self.0)) }
    }
}
