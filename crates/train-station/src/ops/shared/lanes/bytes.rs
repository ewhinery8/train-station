//! Byte SIMD for Bool logical ops.

use crate::ops::shared::arch;

use crate::ops::shared::lanes::ByteLanes;
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x16(arch::__m128i);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x32(arch::__m256i);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct U8x64(arch::__m512i);
impl ByteLanes for U8x16 {
    const WIDTH: usize = 16;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized bytes.
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm_loadu_si128(ptr.cast())) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive bytes.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { arch::_mm_storeu_si128(ptr.cast(), self.0) }
    }

    #[inline(always)]
    fn bit_and(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm_and_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_or(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm_or_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm_xor_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm_set1_epi8(value as i8)) }
    }
}

impl ByteLanes for U8x32 {
    const WIDTH: usize = 32;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized bytes.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm256_loadu_si256(ptr.cast())) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive bytes.
    /// The host supports AVX2.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { arch::_mm256_storeu_si256(ptr.cast(), self.0) }
    }

    #[inline(always)]
    fn bit_and(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm256_and_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_or(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm256_or_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm256_xor_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm256_set1_epi8(value as i8)) }
    }
}

impl ByteLanes for U8x64 {
    const WIDTH: usize = 64;
    /// # Safety
    /// `ptr` addresses `WIDTH` initialized bytes.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm512_loadu_si512(ptr.cast())) }
    }

    /// # Safety
    /// `ptr` addresses `WIDTH` exclusive bytes.
    /// The host supports AVX-512F.
    #[inline(always)]
    unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { arch::_mm512_storeu_si512(ptr.cast(), self.0) }
    }

    #[inline(always)]
    fn bit_and(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm512_and_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_or(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm512_or_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm512_xor_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        // SAFETY: byte SIMD intrinsic on registers, or a pointer the caller proved covers this lane width.
        unsafe { Self(arch::_mm512_set1_epi8(value as i8)) }
    }
}
