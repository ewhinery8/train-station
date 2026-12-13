//! SSE2 F32x4 lanes.

use crate::ops::shared::arch;

use crate::ops::shared::lanes::{
    F64x2, LaneMask, Lanes, QUIET_NAN_BIT, TWO_POW_23, WideBinary, WideTernary, WideUnary,
};
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x4(arch::__m128);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F32x4Mask(arch::__m128);
impl LaneMask for F32x4Mask {
    #[inline(always)]
    fn none() -> Self {
        // SAFETY: setzero needs no target feature beyond SSE baseline for this crate's x86.
        unsafe { Self(arch::_mm_setzero_ps()) }
    }

    #[inline(always)]
    fn first_n(count: usize) -> Self {
        let bits = match count.min(4) {
            0 => 0u8,
            1 => 0x01,
            2 => 0x03,
            3 => 0x07,
            _ => 0x0f,
        };
        // SAFETY: SSE2 inserts of constants.
        unsafe {
            Self(arch::_mm_castsi128_ps(arch::_mm_set_epi32(
                if bits & 8 != 0 { -1 } else { 0 },
                if bits & 4 != 0 { -1 } else { 0 },
                if bits & 2 != 0 { -1 } else { 0 },
                if bits & 1 != 0 { -1 } else { 0 },
            )))
        }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: movemask is SSE.
        unsafe { arch::_mm_movemask_ps(self.0) != 0 }
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        // SAFETY: and_ps is SSE.
        unsafe { Self(arch::_mm_and_ps(self.0, other.0)) }
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_or_ps(self.0, other.0)) }
    }
}

impl F32x4 {
    /// `copysign(integral, self)` where `|self| < 2^23`; elsewhere `self` with
    /// NaN quieted, matching `roundps`.
    #[inline(always)]
    fn integral_select(self, magnitude: arch::__m128, integral: arch::__m128) -> Self {
        // SAFETY: SSE/SSE2 bitwise ops and compares on registers.
        unsafe {
            let sign = arch::_mm_set1_ps(-0.0);
            let signed = arch::_mm_or_ps(integral, arch::_mm_and_ps(self.0, sign));

            let quiet = arch::_mm_castsi128_ps(arch::_mm_set1_epi32(QUIET_NAN_BIT as i32));
            let nan = arch::_mm_cmpunord_ps(self.0, self.0);
            let passthrough = arch::_mm_or_ps(self.0, arch::_mm_and_ps(nan, quiet));
            let small = arch::_mm_cmplt_ps(magnitude, arch::_mm_set1_ps(TWO_POW_23));

            Self(arch::_mm_or_ps(
                arch::_mm_and_ps(small, signed),
                arch::_mm_andnot_ps(small, passthrough),
            ))
        }
    }

    #[inline(always)]
    fn widen_low(self) -> F64x2 {
        // SAFETY: SSE2 conversion of lanes 0 and 1 on a register.
        unsafe { F64x2(arch::_mm_cvtps_pd(self.0)) }
    }

    #[inline(always)]
    fn widen_high(self) -> F64x2 {
        // SAFETY: SSE2 conversion of lanes 2 and 3 on a register.
        unsafe { F64x2(arch::_mm_cvtps_pd(arch::_mm_movehl_ps(self.0, self.0))) }
    }

    #[inline(always)]
    fn narrow(low: F64x2, high: F64x2) -> Self {
        // SAFETY: SSE2 conversions on registers; `cvtpd2ps` fills lanes 0 and 1.
        unsafe {
            Self(arch::_mm_movelh_ps(
                arch::_mm_cvtpd_ps(low.0),
                arch::_mm_cvtpd_ps(high.0),
            ))
        }
    }
}

impl Lanes for F32x4 {
    type Mask = F32x4Mask;
    type Bits = arch::__m128i;
    const WIDTH: usize = 4;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized elements (possibly unaligned).
    #[inline(always)]
    unsafe fn load(ptr: *const f32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_loadu_ps(ptr)) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive element slots.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut f32) {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { arch::_mm_storeu_ps(ptr, self.0) }
    }

    /// # Safety
    /// Active lanes of `mask` address initialized elements; inactive lanes are not loaded.
    #[inline(always)]
    unsafe fn load_masked(ptr: *const f32, mask: Self::Mask) -> Self {
        // SSE2 has no maskload; gather active lanes via scalar. Only active lanes touch memory.
        let mut tmp = [0f32; 4];
        // SAFETY: SSE movemask reads only this register.
        let bits = unsafe { arch::_mm_movemask_ps(mask.0) } as u32;

        let mut i = 0;
        while i < 4 {
            if bits & (1 << i) != 0 {
                // SAFETY: active lane is initialized.
                unsafe { tmp[i] = ptr.add(i).read() }
            }
            i += 1;
        }

        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_loadu_ps(tmp.as_ptr())) }
    }

    /// # Safety
    /// Active lanes of `mask` address exclusive element slots; inactive lanes are not stored.
    #[inline(always)]
    unsafe fn store_masked(self, ptr: *mut f32, mask: Self::Mask) {
        // SAFETY: SSE movemask reads only this register.
        let bits = unsafe { arch::_mm_movemask_ps(mask.0) } as u32;

        let mut tmp = [0f32; 4];
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { arch::_mm_storeu_ps(tmp.as_mut_ptr(), self.0) }

        let mut i = 0;
        while i < 4 {
            if bits & (1 << i) != 0 {
                // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
                unsafe { ptr.add(i).write(tmp[i]) }
            }
            i += 1;
        }
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_set1_ps(value)) }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_add_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_sub_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_mul_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_div_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_sqrt_ps(self.0)) }
    }

    #[inline(always)]
    fn fma(self, mul: Self, add: Self) -> Self {
        // SAFETY: SSE2 packed-double FMA emulation on registers already loaded.
        unsafe { Self(f32x4_fma(self.0, mul.0, add.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let sign = arch::_mm_set1_ps(-0.0);
            Self(arch::_mm_andnot_ps(sign, self.0))
        }
    }

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let sign = arch::_mm_set1_ps(-0.0);
            Self(arch::_mm_xor_ps(self.0, sign))
        }
    }

    #[inline(always)]
    fn and_u32(self, mask: u32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let bits = arch::_mm_castsi128_ps(arch::_mm_set1_epi32(mask as i32));
            Self(arch::_mm_and_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn or_u32(self, mask: u32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let bits = arch::_mm_castsi128_ps(arch::_mm_set1_epi32(mask as i32));
            Self(arch::_mm_or_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn xor_u32(self, mask: u32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let bits = arch::_mm_castsi128_ps(arch::_mm_set1_epi32(mask as i32));
            Self(arch::_mm_xor_ps(self.0, bits))
        }
    }

    #[inline(always)]
    fn i32_bits_to_f32(self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_cvtepi32_ps(arch::_mm_castps_si128(self.0))) }
    }

    #[inline(always)]
    fn trunc_to_i32_bits(self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_castsi128_ps(arch::_mm_cvttps_epi32(self.0))) }
    }

    #[inline(always)]
    fn add_i32_bits(self, rhs: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            Self(arch::_mm_castsi128_ps(arch::_mm_add_epi32(
                arch::_mm_castps_si128(self.0),
                arch::_mm_castps_si128(rhs.0),
            )))
        }
    }

    #[inline(always)]
    fn shr_u32(self, imm: i32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let count = arch::_mm_cvtsi32_si128(imm);
            Self(arch::_mm_castsi128_ps(arch::_mm_srl_epi32(
                arch::_mm_castps_si128(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn shl_u32(self, imm: i32) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let count = arch::_mm_cvtsi32_si128(imm);
            Self(arch::_mm_castsi128_ps(arch::_mm_sll_epi32(
                arch::_mm_castps_si128(self.0),
                count,
            )))
        }
    }

    #[inline(always)]
    fn cmpeq(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmpeq_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmpne(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmpneq_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmplt(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmplt_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmple(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmple_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmpgt(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmpgt_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn cmpge(self, rhs: Self) -> Self::Mask {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { F32x4Mask(arch::_mm_cmpge_ps(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn select(mask: Self::Mask, if_true: Self, if_false: Self) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            Self(arch::_mm_or_ps(
                arch::_mm_and_ps(mask.0, if_true.0),
                arch::_mm_andnot_ps(mask.0, if_false.0),
            ))
        }
    }

    #[inline(always)]
    fn to_bits(self) -> Self::Bits {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { arch::_mm_castps_si128(self.0) }
    }

    #[inline(always)]
    fn from_bits(bits: Self::Bits) -> Self {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe { Self(arch::_mm_castsi128_ps(bits)) }
    }

    /// SSE2 has no `roundps`: add/subtract `2^23` under the default
    /// round-to-nearest-even mode on `|x| < 2^23`, then restore the sign.
    #[inline(always)]
    fn round(self) -> Self {
        let magnitude = self.abs().0;
        // SAFETY: SSE2 arithmetic on registers.
        let rounded = unsafe {
            let shift = arch::_mm_set1_ps(TWO_POW_23);
            arch::_mm_sub_ps(arch::_mm_add_ps(magnitude, shift), shift)
        };

        self.integral_select(magnitude, rounded)
    }

    /// `cvttps2dq` is exact on `|x| < 2^23`; the sign restores `-0`.
    #[inline(always)]
    fn trunc(self) -> Self {
        // SAFETY: SSE2 conversions on registers.
        let truncated = unsafe { arch::_mm_cvtepi32_ps(arch::_mm_cvttps_epi32(self.0)) };
        self.integral_select(self.abs().0, truncated)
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
    #[inline(always)]
    unsafe fn store_bool_mask(mask: Self::Mask, out: *mut u8, active: Self::Mask) {
        // SAFETY: SSE2 intrinsic on registers, or a pointer the caller proved covers these four lanes.
        unsafe {
            let bits = arch::_mm_srli_epi32(arch::_mm_castps_si128(mask.0), 31);
            let packed = arch::_mm_packs_epi16(
                arch::_mm_packs_epi32(bits, arch::_mm_setzero_si128()),
                arch::_mm_setzero_si128(),
            );

            let mut bytes = [0u8; 16];
            arch::_mm_storeu_si128(bytes.as_mut_ptr().cast(), packed);

            let active_bits = arch::_mm_movemask_ps(active.0) as u32;
            let mut i = 0;
            while i < 4 {
                if active_bits & (1 << i) != 0 {
                    out.add(i).write(bytes[i]);
                }
                i += 1;
            }
        }
    }
}

/// Both 32-bit halves equal, as an all-ones or all-zeros mask per 64-bit lane.
///
/// # Safety
/// The host supports SSE2; the operands are register values and no memory is touched.
#[inline(always)]
unsafe fn eq64(left: arch::__m128i, right: arch::__m128i) -> arch::__m128i {
    // SAFETY: SSE2 integer compare; both operands are register masks.
    unsafe {
        let equal = arch::_mm_cmpeq_epi32(left, right);
        let swapped = arch::_mm_shuffle_epi32(equal, 0xB1);
        arch::_mm_and_si128(equal, swapped)
    }
}

/// f32 product is exact in f64. Round the sum to odd, then the caller rounds to f32.
///
/// # Safety
/// The host supports SSE2; the operands are register values and no memory is touched.
#[inline(always)]
unsafe fn odd_pair(factor: arch::__m128d, mul: arch::__m128d, add: arch::__m128d) -> arch::__m128d {
    // SAFETY: SSE2 packed doubles. No memory. Inf and NaN lanes are left unchanged.
    unsafe {
        let product = arch::_mm_mul_pd(factor, mul);
        let sum = arch::_mm_add_pd(product, add);
        let intermediate = arch::_mm_sub_pd(sum, product);
        let error = arch::_mm_add_pd(
            arch::_mm_sub_pd(add, intermediate),
            arch::_mm_sub_pd(product, arch::_mm_sub_pd(sum, intermediate)),
        );

        let bits = arch::_mm_castpd_si128(sum);
        let zero_i = arch::_mm_setzero_si128();
        let one = arch::_mm_set1_epi64x(1);
        let sign = arch::_mm_set1_epi64x(i64::MIN);
        let even = eq64(arch::_mm_and_si128(bits, one), zero_i);
        let absolute = arch::_mm_andnot_pd(arch::_mm_set1_pd(-0.0), sum);
        let nonfinite = arch::_mm_or_pd(
            arch::_mm_cmpeq_pd(absolute, arch::_mm_set1_pd(f64::INFINITY)),
            arch::_mm_cmpunord_pd(sum, sum),
        );
        let finite =
            arch::_mm_castpd_si128(arch::_mm_andnot_pd(nonfinite, arch::_mm_cmpeq_pd(sum, sum)));
        let inexact = arch::_mm_castpd_si128(arch::_mm_cmpneq_pd(error, arch::_mm_setzero_pd()));
        let adjust = arch::_mm_and_si128(even, arch::_mm_and_si128(finite, inexact));

        let negative = eq64(arch::_mm_and_si128(bits, sign), sign);
        let plus = arch::_mm_add_epi64(bits, one);
        let minus = arch::_mm_sub_epi64(bits, one);
        let neg_zero = eq64(bits, sign);
        let pos_zero = eq64(bits, zero_i);

        let up_neg = arch::_mm_or_si128(
            arch::_mm_and_si128(neg_zero, one),
            arch::_mm_andnot_si128(neg_zero, minus),
        );
        let up = arch::_mm_or_si128(
            arch::_mm_andnot_si128(negative, plus),
            arch::_mm_and_si128(negative, up_neg),
        );
        let down_pos = arch::_mm_or_si128(
            arch::_mm_and_si128(pos_zero, arch::_mm_or_si128(sign, one)),
            arch::_mm_andnot_si128(pos_zero, minus),
        );
        let down = arch::_mm_or_si128(
            arch::_mm_andnot_si128(negative, down_pos),
            arch::_mm_and_si128(negative, plus),
        );

        let up_mask = arch::_mm_castpd_si128(arch::_mm_cmpgt_pd(error, arch::_mm_setzero_pd()));
        let chosen = arch::_mm_or_si128(
            arch::_mm_and_si128(up_mask, up),
            arch::_mm_andnot_si128(up_mask, down),
        );
        let blended = arch::_mm_or_si128(
            arch::_mm_and_si128(adjust, chosen),
            arch::_mm_andnot_si128(adjust, bits),
        );

        arch::_mm_castsi128_pd(blended)
    }
}

/// Outlined so each elementwise FMA site is one call. The body stays packed SSE2.
///
/// # Safety
/// The host supports SSE2; the operands are register values and no memory is touched.
#[inline(never)]
unsafe fn f32x4_fma(factor: arch::__m128, mul: arch::__m128, add: arch::__m128) -> arch::__m128 {
    // SAFETY: SSE2 converts each pair of f32 lanes through packed f64 and back.
    unsafe {
        let low = odd_pair(
            arch::_mm_cvtps_pd(factor),
            arch::_mm_cvtps_pd(mul),
            arch::_mm_cvtps_pd(add),
        );
        let high = odd_pair(
            arch::_mm_cvtps_pd(arch::_mm_movehl_ps(factor, factor)),
            arch::_mm_cvtps_pd(arch::_mm_movehl_ps(mul, mul)),
            arch::_mm_cvtps_pd(arch::_mm_movehl_ps(add, add)),
        );

        arch::_mm_movelh_ps(arch::_mm_cvtpd_ps(low), arch::_mm_cvtpd_ps(high))
    }
}
