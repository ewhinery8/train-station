//! AVX-512F eight-lane F64 register as an element-generic [`LaneOps`] type.
//!
//! Compiled on every x86 build; executed only where the host has AVX-512F
//! (hardware-validation backlog).

use crate::ops::shared::arch;

use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{
    CompareLanes, DEFAULT_NAN_F64, LaneOps, QUIET_NAN_BIT_F64, f64_body_hooks, store_bits_as_bools,
};
use crate::ops::shared::lanes::{LaneMask, WideLanes};

/// Eight f64 lanes: one half of an [`F32x16`](crate::ops::shared::lanes::F32x16).
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x8(pub(crate) arch::__m512d);
/// Compare result of [`F64x8`]: one bit per lane.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F64x8Mask(pub(crate) arch::__mmask8);
impl LaneMask for F64x8Mask {
    #[inline(always)]
    fn none() -> Self {
        Self(0)
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        let lanes = count.min(8);
        Self(((1u16 << lanes) - 1) as arch::__mmask8)
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl LaneOps for F64x8 {
    type Elem = f64;
    type Mask = F64x8Mask;
    const WIDTH: usize = 8;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn load(ptr: *const f64) -> Self {
        // SAFETY: eight initialized f64 values, alignment not required.
        unsafe { Self(arch::_mm512_loadu_pd(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f64) {
        // SAFETY: eight exclusive f64 slots, alignment not required.
        unsafe { arch::_mm512_storeu_pd(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f64, mask: F64x8Mask) -> Self {
        // SAFETY: a masked load reads only the active lanes.
        unsafe { Self(arch::_mm512_maskz_loadu_pd(mask.0, ptr)) }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f64, mask: F64x8Mask) {
        // SAFETY: a masked store writes only the active lanes.
        unsafe { arch::_mm512_mask_storeu_pd(ptr, mask.0, self.0) }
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
        // SAFETY: AVX-512F round-toward-zero on registers.
        unsafe {
            Self(arch::_mm512_roundscale_pd(
                self.0,
                arch::_MM_FROUND_TO_ZERO | arch::_MM_FROUND_NO_EXC,
            ))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> F64x8Mask {
        <Self as WideLanes>::cmpeq(self, rhs)
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F unordered not-equal compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_NEQ_UQ)) }
    }

    #[inline(always)]
    fn select(mask: F64x8Mask, if_true: Self, if_false: Self) -> Self {
        <Self as WideLanes>::select(mask, if_true, if_false)
    }

    #[inline(always)]
    fn quieted(self) -> Self {
        // AVX-512F integer form; `_mm512_or_pd` needs AVX-512DQ.
        // SAFETY: AVX-512F bitwise or with the splatted quiet bit.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_or_si512(
                arch::_mm512_castpd_si512(self.0),
                arch::_mm512_set1_epi64(QUIET_NAN_BIT_F64 as i64),
            )))
        }
    }

    #[inline(always)]
    fn default_nan() -> Self {
        <Self as WideLanes>::splat(f64::from_bits(DEFAULT_NAN_F64))
    }
    f64_body_hooks!();
}

impl CompareLanes for F64x8 {
    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x8Mask {
        <Self as WideLanes>::cmplt(self, rhs)
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x8Mask {
        <Self as WideLanes>::cmple(self, rhs)
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x8Mask {
        <Self as WideLanes>::cmpgt(self, rhs)
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x8Mask {
        <Self as WideLanes>::cmpge(self, rhs)
    }

    /// # Safety
    /// `out` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: F64x8Mask, out: *mut u8) {
        // SAFETY: the mask bits are a register value; 8 exclusive output bytes.
        unsafe { store_bits_as_bools::<8>(u32::from(mask.0), out) }
    }
}

impl WideLanes for F64x8 {
    type Mask = F64x8Mask;
    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: AVX-512F broadcast into a register.
        unsafe { Self(arch::_mm512_set1_pd(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F arithmetic on registers.
        unsafe { Self(arch::_mm512_add_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F arithmetic on registers.
        unsafe { Self(arch::_mm512_sub_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F arithmetic on registers.
        unsafe { Self(arch::_mm512_mul_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F arithmetic on registers.
        unsafe { Self(arch::_mm512_div_pd(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: AVX-512F sign clear on a register.
        unsafe { Self(arch::_mm512_abs_pd(self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // AVX-512F integer form; `_mm512_xor_pd` needs AVX-512DQ.
        // SAFETY: AVX-512F bitwise op on a register.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_xor_si512(
                arch::_mm512_castpd_si512(self.0),
                arch::_mm512_set1_epi64(i64::MIN),
            )))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_EQ_OQ)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_LT_OQ)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_LE_OQ)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_GT_OQ)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> F64x8Mask {
        // SAFETY: AVX-512F compare on registers.
        unsafe { F64x8Mask(arch::_mm512_cmp_pd_mask(self.0, rhs.0, arch::_CMP_GE_OQ)) }
    }

    #[inline(always)]
    fn select(mask: F64x8Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: AVX-512F blend on registers.
        unsafe { Self(arch::_mm512_mask_blend_pd(mask.0, if_false.0, if_true.0)) }
    }

    #[inline(always)]
    fn shl52_bits(self) -> Self {
        // SAFETY: AVX-512F integer shift on a register.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_slli_epi64(
                arch::_mm512_castpd_si512(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn add_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F integer add on registers.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_add_epi64(
                arch::_mm512_castpd_si512(self.0),
                arch::_mm512_castpd_si512(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr52_bits(self) -> Self {
        // SAFETY: AVX-512F integer shift on a register.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_srli_epi64(
                arch::_mm512_castpd_si512(self.0),
                52,
            )))
        }
    }

    #[inline(always)]
    fn and_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX-512F integer AND on registers.
        unsafe {
            Self(arch::_mm512_castsi512_pd(arch::_mm512_and_si512(
                arch::_mm512_castpd_si512(self.0),
                arch::_mm512_castpd_si512(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: AVX-512F square root on a register.
        unsafe { Self(arch::_mm512_sqrt_pd(self.0)) }
    }
}
