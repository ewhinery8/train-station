//! Published F32 Matmul NaNs have one bit pattern; every other result keeps its bits.

use super::kernels::microkernel::{Micro, c_ptr};

pub(super) const CANONICAL_NAN: f32 = f32::from_bits(0xffc00000);

#[inline(always)]
pub(super) fn scalar(value: f32) -> f32 {
    if value.is_nan() { CANONICAL_NAN } else { value }
}

/// # Safety
/// `(row, col)` is one live exclusive C element in this joined panel.
#[inline(always)]
pub(super) unsafe fn scalar_store(panel: Micro, (row, col): (usize, usize), value: f32) {
    let value = if panel.finish_nan {
        scalar(value)
    } else {
        value
    };
    // SAFETY: caller owns exactly this live output element.
    unsafe { c_ptr(panel, row, col).write(value) };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;

/// # Safety
/// AVX2 is enabled; the joined panel owns eight contiguous C elements at this coordinate.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) unsafe fn store_avx2(panel: Micro, (row, col): (usize, usize), value: arch::__m256) {
    // SAFETY: caller's target-feature body and checked full vector C span.
    unsafe {
        let value = if panel.finish_nan {
            arch::_mm256_blendv_ps(
                value,
                arch::_mm256_set1_ps(CANONICAL_NAN),
                arch::_mm256_cmp_ps::<{ arch::_CMP_UNORD_Q }>(value, value),
            )
        } else {
            value
        };

        arch::_mm256_storeu_ps(c_ptr(panel, row, col), value);
    }
}

/// # Safety
/// AVX512F is enabled; the joined panel owns sixteen contiguous C elements here.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) unsafe fn store_avx512(panel: Micro, (row, col): (usize, usize), value: arch::__m512) {
    // SAFETY: caller's target-feature body and checked full vector C span.
    unsafe {
        let value = if panel.finish_nan {
            arch::_mm512_mask_mov_ps(
                value,
                arch::_mm512_cmp_ps_mask::<{ arch::_CMP_UNORD_Q }>(value, value),
                arch::_mm512_set1_ps(CANONICAL_NAN),
            )
        } else {
            value
        };

        arch::_mm512_storeu_ps(c_ptr(panel, row, col), value);
    }
}
