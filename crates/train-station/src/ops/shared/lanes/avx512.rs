//! AVX-512F F32x16 lanes.

#![allow(clippy::unnecessary_cast)]
use crate::ops::shared::arch;

use crate::ops::shared::lanes::{F64x8, LaneMask, Lanes, WideBinary, WideTernary, WideUnary};
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x16(arch::__m512);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x16Mask(arch::__mmask16);
impl LaneMask for F32x16Mask {
    #[inline(always)]
    fn none() -> Self {
        Self(0)
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        let n = count.min(16);
        if n == 0 {
            Self(0)
        } else if n == 16 {
            Self(0xffff)
        } else {
            Self(((1u16 << n) - 1) as arch::__mmask16)
        }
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

impl F32x16 {
    #[inline(always)]
    fn widen_low(self) -> F64x8 {
        // SAFETY: AVX-512F conversion of lanes 0..8 on a register.
        unsafe { F64x8(arch::_mm512_cvtps_pd(arch::_mm512_castps512_ps256(self.0))) }
    }

    #[inline(always)]
    fn widen_high(self) -> F64x8 {
        // SAFETY: AVX-512F conversion of lanes 8..16 on a register. The extract is
        // the F64x4 form (AVX-512F); `_mm512_extractf32x8_ps` would need AVX-512DQ.
        unsafe {
            let high = arch::_mm512_extractf64x4_pd(arch::_mm512_castps_pd(self.0), 1);
            F64x8(arch::_mm512_cvtps_pd(arch::_mm256_castpd_ps(high)))
        }
    }

    #[inline(always)]
    fn narrow(low: F64x8, high: F64x8) -> Self {
        // SAFETY: AVX-512F conversions on registers; each `vcvtpd2ps` fills one 256-bit half.
        unsafe {
            let low = arch::_mm256_castps_pd(arch::_mm512_cvtpd_ps(low.0));
            let high = arch::_mm256_castps_pd(arch::_mm512_cvtpd_ps(high.0));
            Self(arch::_mm512_castpd_ps(arch::_mm512_insertf64x4(
                arch::_mm512_castpd256_pd512(low),
                high,
                1,
            )))
        }
    }
}

impl Lanes for F32x16 {
    type Mask = F32x16Mask;
    type Bits = arch::__m512i;
    const WIDTH: usize = 16;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn load(ptr: *const f32) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_loadu_ps(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f32) {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { arch::_mm512_storeu_ps(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f32, mask: Self::Mask) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_maskz_loadu_ps(mask.0, ptr)) }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f32, mask: Self::Mask) {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { arch::_mm512_mask_storeu_ps(ptr.cast(), mask.0, self.0) }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_set1_ps(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_add_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_sub_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_mul_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_div_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_sqrt_ps(self.0)) }
    }

    #[inline(always)]
    fn fma(self, mul: Self, add: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_fmadd_ps(self.0, mul.0, add.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_abs_ps(self.0)) }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        self.xor_u32(0x8000_0000)
    }

    #[inline(always)]
    fn and_u32(self, mask: u32) -> Self {
        // AVX512F integer form; `_mm512_and_ps` needs AVX512DQ.
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_castsi512_ps(arch::_mm512_and_epi32(
                arch::_mm512_castps_si512(self.0),
                arch::_mm512_set1_epi32(mask as i32),
            )))
        }
    }

    #[inline(always)]
    fn or_u32(self, mask: u32) -> Self {
        // AVX512F integer form; `_mm512_or_ps` needs AVX512DQ.
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_castsi512_ps(arch::_mm512_or_epi32(
                arch::_mm512_castps_si512(self.0),
                arch::_mm512_set1_epi32(mask as i32),
            )))
        }
    }

    #[inline(always)]
    fn xor_u32(self, mask: u32) -> Self {
        // AVX512F integer form; `_mm512_xor_ps` needs AVX512DQ.
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_castsi512_ps(arch::_mm512_xor_epi32(
                arch::_mm512_castps_si512(self.0),
                arch::_mm512_set1_epi32(mask as i32),
            )))
        }
    }

    #[inline(always)]
    fn i32_bits_to_f32(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_cvtepi32_ps(arch::_mm512_castps_si512(self.0))) }
    }

    #[inline(always)]
    fn trunc_to_i32_bits(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_castsi512_ps(arch::_mm512_cvttps_epi32(self.0))) }
    }

    #[inline(always)]
    fn add_i32_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_castsi512_ps(arch::_mm512_add_epi32(
                arch::_mm512_castps_si512(self.0),
                arch::_mm512_castps_si512(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr_u32(self, imm: i32) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            let count = arch::_mm512_set1_epi32(imm);
            Self(arch::_mm512_castsi512_ps(arch::_mm512_srlv_epi32(
                arch::_mm512_castps_si512(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn shl_u32(self, imm: i32) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            let count = arch::_mm512_set1_epi32(imm);
            Self(arch::_mm512_castsi512_ps(arch::_mm512_sllv_epi32(
                arch::_mm512_castps_si512(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_EQ_OQ)) }
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_NEQ_UQ)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_LT_OQ)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_LE_OQ)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_GT_OQ)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { F32x16Mask(arch::_mm512_cmp_ps_mask(self.0, rhs.0, arch::_CMP_GE_OQ)) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_mask_blend_ps(mask.0, if_false.0, if_true.0)) }
    }

    #[inline(always)]
    fn to_bits(self) -> Self::Bits {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { arch::_mm512_castps_si512(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: Self::Bits) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe { Self(arch::_mm512_castsi512_ps(bits)) }
    }

    #[inline(always)]
    fn round(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_roundscale_ps(
                self.0,
                arch::_MM_FROUND_TO_NEAREST_INT | arch::_MM_FROUND_NO_EXC,
            ))
        }
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            Self(arch::_mm512_roundscale_ps(
                self.0,
                arch::_MM_FROUND_TO_ZERO | arch::_MM_FROUND_NO_EXC,
            ))
        }
    }

    #[inline(always)]
    fn map_wide<B: WideUnary>(self, body: B) -> Self {
        Self::narrow(body.apply(self.widen_low()), body.apply(self.widen_high()))
    }

    #[inline(always)]
    fn map_wide_pair<B: WideBinary>(self, other: Self, body: B) -> Self {
        Self::narrow(
            body.apply(self.widen_low(), other.widen_low()),
            body.apply(self.widen_high(), other.widen_high()),
        )
    }

    #[inline(always)]
    fn map_wide_triple<B: WideTernary>(self, second: Self, third: Self, body: B) -> Self {
        Self::narrow(
            body.apply(self.widen_low(), second.widen_low(), third.widen_low()),
            body.apply(self.widen_high(), second.widen_high(), third.widen_high()),
        )
    }

    /// # Safety
    /// `out` has `WIDTH` exclusive u8 slots; only active `mask` lanes are written when `active` is
    /// narrower than `WIDTH`.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8, active: Self::Mask) {
        // SAFETY: AVX-512 intrinsic on registers, or a pointer the caller proved covers these sixteen lanes.
        unsafe {
            let bytes = arch::_mm512_cvtepi32_epi8(arch::_mm512_maskz_set1_epi32(mask.0, 1));
            let mut tmp = [0u8; 16];
            arch::_mm_storeu_si128(tmp.as_mut_ptr().cast(), bytes);

            let active_bits = active.0 as u16;
            let mut i = 0;
            while i < 16 {
                if active_bits & (1u16 << i) != 0 {
                    out.add(i).write(tmp[i]);
                }
                i += 1;
            }
        }
    }
}
