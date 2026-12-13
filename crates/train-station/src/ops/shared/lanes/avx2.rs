//! AVX2 F32x8 lanes.

use crate::ops::shared::arch;

use crate::ops::shared::lanes::{
    F64x4, LaneMask, Lanes, WideBinary, WideTernary, WideUnary, avx2_tail_mask_bits,
};
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x8(arch::__m256);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x8Mask(arch::__m256);
impl LaneMask for F32x8Mask {
    #[inline(always)]
    fn none() -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_setzero_ps()) }
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        let bits = avx2_tail_mask_bits(count.min(8));
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            Self(arch::_mm256_castsi256_ps(arch::_mm256_loadu_si256(
                bits.as_ptr().cast(),
            )))
        }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { arch::_mm256_movemask_ps(self.0) != 0 }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_and_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_or_ps(self.0, other.0)) }
    }
}

impl F32x8 {
    #[inline(always)]
    fn widen_low(self) -> F64x4 {
        // SAFETY: AVX conversion of lanes 0..4 on a register.
        unsafe { F64x4(arch::_mm256_cvtps_pd(arch::_mm256_castps256_ps128(self.0))) }
    }

    #[inline(always)]
    fn widen_high(self) -> F64x4 {
        // SAFETY: AVX conversion of lanes 4..8 on a register.
        unsafe {
            F64x4(arch::_mm256_cvtps_pd(arch::_mm256_extractf128_ps(
                self.0, 1,
            )))
        }
    }

    #[inline(always)]
    fn narrow(low: F64x4, high: F64x4) -> Self {
        // SAFETY: AVX conversions on registers; each `vcvtpd2ps` fills one 128-bit half.
        unsafe {
            Self(arch::_mm256_insertf128_ps(
                arch::_mm256_castps128_ps256(arch::_mm256_cvtpd_ps(low.0)),
                arch::_mm256_cvtpd_ps(high.0),
                1,
            ))
        }
    }
}

impl Lanes for F32x8 {
    type Mask = F32x8Mask;
    type Bits = arch::__m256i;
    const WIDTH: usize = 8;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn load(ptr: *const f32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_loadu_ps(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f32) {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { arch::_mm256_storeu_ps(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f32, mask: Self::Mask) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            Self(arch::_mm256_maskload_ps(
                ptr,
                arch::_mm256_castps_si256(mask.0),
            ))
        }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f32, mask: Self::Mask) {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            arch::_mm256_maskstore_ps(ptr, arch::_mm256_castps_si256(mask.0), self.0);
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_set1_ps(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_add_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_sub_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_mul_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_div_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_sqrt_ps(self.0)) }
    }

    #[inline(always)]
    fn fma(self, mul: Self, add: Self) -> Self {
        // Hardware FMA only when the body asks; requires fma feature on the driver.
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_fmadd_ps(self.0, mul.0, add.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let sign = arch::_mm256_set1_ps(-0.0);
            Self(arch::_mm256_andnot_ps(sign, self.0))
        }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let sign = arch::_mm256_set1_ps(-0.0);
            Self(arch::_mm256_xor_ps(self.0, sign))
        }
    }

    #[inline(always)]
    fn and_u32(self, mask: u32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let bits = arch::_mm256_castsi256_ps(arch::_mm256_set1_epi32(mask as i32));
            Self(arch::_mm256_and_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn or_u32(self, mask: u32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let bits = arch::_mm256_castsi256_ps(arch::_mm256_set1_epi32(mask as i32));
            Self(arch::_mm256_or_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn xor_u32(self, mask: u32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let bits = arch::_mm256_castsi256_ps(arch::_mm256_set1_epi32(mask as i32));
            Self(arch::_mm256_xor_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn i32_bits_to_f32(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_cvtepi32_ps(arch::_mm256_castps_si256(self.0))) }
    }

    #[inline(always)]
    fn trunc_to_i32_bits(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_castsi256_ps(arch::_mm256_cvttps_epi32(self.0))) }
    }

    #[inline(always)]
    fn add_i32_bits(self, rhs: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            Self(arch::_mm256_castsi256_ps(arch::_mm256_add_epi32(
                arch::_mm256_castps_si256(self.0),
                arch::_mm256_castps_si256(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr_u32(self, imm: i32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let count = arch::_mm_cvtsi32_si128(imm);
            Self(arch::_mm256_castsi256_ps(arch::_mm256_srl_epi32(
                arch::_mm256_castps_si256(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn shl_u32(self, imm: i32) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let count = arch::_mm_cvtsi32_si128(imm);
            Self(arch::_mm256_castsi256_ps(arch::_mm256_sll_epi32(
                arch::_mm256_castps_si256(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_EQ_OQ)) }
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_NEQ_UQ)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_LT_OQ)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_LE_OQ)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_GT_OQ)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> Self::Mask {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { F32x8Mask(arch::_mm256_cmp_ps(self.0, rhs.0, arch::_CMP_GE_OQ)) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_blendv_ps(if_false.0, if_true.0, mask.0)) }
    }

    #[inline(always)]
    fn to_bits(self) -> Self::Bits {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { arch::_mm256_castps_si256(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: Self::Bits) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe { Self(arch::_mm256_castsi256_ps(bits)) }
    }

    #[inline(always)]
    fn round(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            Self(arch::_mm256_round_ps(
                self.0,
                arch::_MM_FROUND_TO_NEAREST_INT | arch::_MM_FROUND_NO_EXC,
            ))
        }
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            Self(arch::_mm256_round_ps(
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
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8, active: Self::Mask) {
        // SAFETY: AVX2 intrinsic on registers, or a pointer the caller proved covers these eight lanes.
        unsafe {
            let bits = arch::_mm256_srli_epi32(arch::_mm256_castps_si256(mask.0), 31);
            let shuffle = arch::_mm256_setr_epi8(
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1,
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            );

            let packed = arch::_mm256_shuffle_epi8(bits, shuffle);
            let lo = arch::_mm256_castsi256_si128(packed);
            let hi = arch::_mm256_extracti128_si256(packed, 1);
            let mut bytes = [0u8; 16];
            arch::_mm_storeu_si128(bytes.as_mut_ptr().cast(), arch::_mm_unpacklo_epi32(lo, hi));

            let active_bits = arch::_mm256_movemask_ps(active.0) as u32;
            let mut i = 0;
            while i < 8 {
                if active_bits & (1 << i) != 0 {
                    out.add(i).write(bytes[i]);
                }
                i += 1;
            }
        }
    }
}
