//! AVX2 four-lane F64 register as an element-generic [`LaneOps`] type.

use crate::ops::shared::arch;

use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{
    CompareLanes, DEFAULT_NAN_F64, LaneOps, QUIET_NAN_BIT_F64, f64_body_hooks, store_bits_as_bools,
};
use crate::ops::shared::lanes::{LaneMask, WideLanes};

/// Four f64 lanes: one half of an [`F32x8`](crate::ops::shared::lanes::F32x8).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x4(pub(crate) arch::__m256d);
/// Compare result of [`F64x4`]: all ones per true lane.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x4Mask(pub(crate) arch::__m256d);
impl LaneMask for F64x4Mask {
    #[inline(always)]
    fn none() -> Self {
        // SAFETY: AVX zero register.
        unsafe { Self(arch::_mm256_setzero_pd()) }
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        let lane = |index: usize| if count > index { -1i64 } else { 0 };
        // SAFETY: AVX integer constants reinterpreted as a lane mask.
        unsafe {
            Self(arch::_mm256_castsi256_pd(arch::_mm256_set_epi64x(
                lane(3),
                lane(2),
                lane(1),
                lane(0),
            )))
        }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: AVX movemask reads only this register.
        unsafe { arch::_mm256_movemask_pd(self.0) != 0 }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        // SAFETY: AVX bitwise and on registers.
        unsafe { Self(arch::_mm256_and_pd(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        // SAFETY: AVX bitwise or on registers.
        unsafe { Self(arch::_mm256_or_pd(self.0, other.0)) }
    }
}

impl LaneOps for F64x4 {
    type Elem = f64;
    type Mask = F64x4Mask;
    const WIDTH: usize = 4;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn load(ptr: *const f64) -> Self {
        // SAFETY: four initialized f64 values, alignment not required.
        unsafe { Self(arch::_mm256_loadu_pd(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f64) {
        // SAFETY: four exclusive f64 slots, alignment not required.
        unsafe { arch::_mm256_storeu_pd(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f64, mask: F64x4Mask) -> Self {
        // SAFETY: `vmaskmovpd` reads only the active lanes.
        unsafe {
            Self(arch::_mm256_maskload_pd(
                ptr,
                arch::_mm256_castpd_si256(mask.0),
            ))
        }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f64, mask: F64x4Mask) {
        // SAFETY: `vmaskmovpd` writes only the active lanes.
        unsafe { arch::_mm256_maskstore_pd(ptr, arch::_mm256_castpd_si256(mask.0), self.0) }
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
        // SAFETY: AVX round-toward-zero on registers.
        unsafe {
            Self(arch::_mm256_round_pd(
                self.0,
                arch::_MM_FROUND_TO_ZERO | arch::_MM_FROUND_NO_EXC,
            ))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> F64x4Mask {
        <Self as WideLanes>::cmpeq(self, rhs)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX unordered not-equal compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_NEQ_UQ)) }
    }

    #[inline(always)]
    fn select(mask: F64x4Mask, if_true: Self, if_false: Self) -> Self {
        <Self as WideLanes>::select(mask, if_true, if_false)
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        // SAFETY: AVX bitwise or with the splatted quiet bit.
        unsafe {
            Self(arch::_mm256_or_pd(
                self.0,
                arch::_mm256_castsi256_pd(arch::_mm256_set1_epi64x(QUIET_NAN_BIT_F64 as i64)),
            ))
        }
    }

    #[inline(always)]
    fn default_nan() -> Self {
        <Self as WideLanes>::splat(f64::from_bits(DEFAULT_NAN_F64))
    }
    f64_body_hooks!();
}

impl CompareLanes for F64x4 {
    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x4Mask {
        <Self as WideLanes>::cmplt(self, rhs)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x4Mask {
        <Self as WideLanes>::cmple(self, rhs)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x4Mask {
        <Self as WideLanes>::cmpgt(self, rhs)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x4Mask {
        <Self as WideLanes>::cmpge(self, rhs)
    }

    /// # Safety
    /// `out` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: F64x4Mask, out: *mut u8) {
        // SAFETY: the movemask reads only this register; 4 exclusive output bytes.
        unsafe { store_bits_as_bools::<4>(arch::_mm256_movemask_pd(mask.0) as u32, out) }
    }
}

impl WideLanes for F64x4 {
    type Mask = F64x4Mask;
    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: AVX broadcast into a register.
        unsafe { Self(arch::_mm256_set1_pd(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: AVX arithmetic on registers.
        unsafe { Self(arch::_mm256_add_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: AVX arithmetic on registers.
        unsafe { Self(arch::_mm256_sub_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: AVX arithmetic on registers.
        unsafe { Self(arch::_mm256_mul_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: AVX arithmetic on registers.
        unsafe { Self(arch::_mm256_div_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: AVX bitwise op on registers.
        unsafe { Self(arch::_mm256_andnot_pd(arch::_mm256_set1_pd(-0.0), self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: AVX bitwise op on registers.
        unsafe { Self(arch::_mm256_xor_pd(self.0, arch::_mm256_set1_pd(-0.0))) }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_EQ_OQ)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_LT_OQ)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_LE_OQ)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_GT_OQ)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x4Mask {
        // SAFETY: AVX compare on registers.
        unsafe { F64x4Mask(arch::_mm256_cmp_pd(self.0, rhs.0, arch::_CMP_GE_OQ)) }
    }

    #[inline(always)]
    fn select(mask: F64x4Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: AVX blend on registers.
        unsafe { Self(arch::_mm256_blendv_pd(if_false.0, if_true.0, mask.0)) }
    }

    #[inline(always)]
    fn shl52_bits(self) -> Self {
        // SAFETY: AVX2 integer shift on a register.
        unsafe {
            Self(arch::_mm256_castsi256_pd(arch::_mm256_slli_epi64(
                arch::_mm256_castpd_si256(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn add_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX2 integer add on registers.
        unsafe {
            Self(arch::_mm256_castsi256_pd(arch::_mm256_add_epi64(
                arch::_mm256_castpd_si256(self.0),
                arch::_mm256_castpd_si256(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr52_bits(self) -> Self {
        // SAFETY: AVX2 integer shift on a register.
        unsafe {
            Self(arch::_mm256_castsi256_pd(arch::_mm256_srli_epi64(
                arch::_mm256_castpd_si256(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn and_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX2 integer AND on registers.
        unsafe {
            Self(arch::_mm256_castsi256_pd(arch::_mm256_and_si256(
                arch::_mm256_castpd_si256(self.0),
                arch::_mm256_castpd_si256(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: AVX square root on a register.
        unsafe { Self(arch::_mm256_sqrt_pd(self.0)) }
    }
}
