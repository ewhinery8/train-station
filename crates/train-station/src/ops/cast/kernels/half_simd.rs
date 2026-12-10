//! Packed F32/half conversion without an intermediate tensor. Binary16 widening restores
//! signaling NaN bits that F16C quiets; BF16 conversion is integer bit arithmetic, including
//! subnormals, ties and the scalar table's NaN sign/payload rule.

use crate::dtype::{Bf16, F16};
use crate::ops::shared::arch;

/// # Safety
/// AVX2 and F16C are present; source holds `count` F32 elements and destination has
/// `count` exclusive F16 slots. Neither pointer needs alignment.
#[target_feature(enable = "avx2,f16c")]
pub(in crate::ops::cast) unsafe fn narrow_f16(
    source: *const u8,
    destination: *mut u8,
    count: usize,
) -> bool {
    let source = source.cast::<f32>();
    let destination = destination.cast::<F16>();

    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight initialized F32 inputs and eight exclusive F16 outputs are in bounds.
        unsafe {
            let values = arch::_mm256_loadu_ps(source.add(index));
            let halves = arch::_mm256_cvtps_ph::<{ arch::_MM_FROUND_TO_NEAREST_INT }>(values);
            arch::_mm_storeu_si128(destination.add(index).cast(), halves);
        }
        index += 8;
    }

    for index in index..count {
        // SAFETY: cleanup stays inside the spans and uses unaligned accesses.
        unsafe {
            destination
                .add(index)
                .write_unaligned(F16::from_f32(source.add(index).read_unaligned()));
        }
    }

    false
}

/// # Safety
/// AVX2 and F16C are present; source holds `count` F16 elements and destination has
/// `count` exclusive F32 slots. Neither pointer needs alignment.
#[target_feature(enable = "avx2,f16c")]
pub(in crate::ops::cast) unsafe fn widen_f16(
    source: *const u8,
    destination: *mut u8,
    count: usize,
) -> bool {
    let source = source.cast::<F16>();
    let destination = destination.cast::<f32>();

    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight initialized F16 inputs and eight exclusive F32 outputs are in bounds.
        unsafe {
            let halves = arch::_mm_loadu_si128(source.add(index).cast());
            let bits = arch::_mm256_cvtepu16_epi32(halves);
            let magnitude = arch::_mm256_and_si256(bits, arch::_mm256_set1_epi32(0x7fff));
            let nan = arch::_mm256_cmpgt_epi32(magnitude, arch::_mm256_set1_epi32(0x7c00));
            let payload = arch::_mm256_slli_epi32::<13>(arch::_mm256_and_si256(
                bits,
                arch::_mm256_set1_epi32(0x03ff),
            ));
            let sign = arch::_mm256_slli_epi32::<16>(arch::_mm256_and_si256(
                bits,
                arch::_mm256_set1_epi32(0x8000),
            ));
            let nan_bits = arch::_mm256_or_si256(
                sign,
                arch::_mm256_or_si256(arch::_mm256_set1_epi32(0x7f80_0000), payload),
            );
            let widened = arch::_mm256_castps_si256(arch::_mm256_cvtph_ps(halves));
            let result = arch::_mm256_blendv_epi8(widened, nan_bits, nan);
            arch::_mm256_storeu_ps(destination.add(index), arch::_mm256_castsi256_ps(result));
        }
        index += 8;
    }

    for index in index..count {
        // SAFETY: cleanup stays inside the spans and uses unaligned accesses.
        unsafe {
            destination
                .add(index)
                .write_unaligned(source.add(index).read_unaligned().to_f32());
        }
    }

    false
}

/// # Safety
/// AVX2 is present; source holds `count` F32 elements and destination has `count`
/// exclusive BF16 slots. Neither pointer needs alignment.
#[target_feature(enable = "avx2")]
pub(in crate::ops::cast) unsafe fn narrow_bf16(
    source: *const u8,
    destination: *mut u8,
    count: usize,
) -> bool {
    let source = source.cast::<f32>();
    let destination = destination.cast::<Bf16>();

    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight initialized F32 inputs and eight exclusive BF16 outputs are in bounds.
        unsafe {
            let bits = arch::_mm256_loadu_si256(source.add(index).cast());
            let high = arch::_mm256_srli_epi32::<16>(bits);
            let odd = arch::_mm256_and_si256(high, arch::_mm256_set1_epi32(1));
            let bias = arch::_mm256_add_epi32(arch::_mm256_set1_epi32(0x7fff), odd);
            let rounded = arch::_mm256_srli_epi32::<16>(arch::_mm256_add_epi32(bits, bias));
            let magnitude = arch::_mm256_and_si256(bits, arch::_mm256_set1_epi32(0x7fff_ffff));
            let nan = arch::_mm256_cmpgt_epi32(magnitude, arch::_mm256_set1_epi32(0x7f80_0000));
            let quiet = arch::_mm256_or_si256(high, arch::_mm256_set1_epi32(0x0040));
            let result = arch::_mm256_blendv_epi8(rounded, quiet, nan);
            let halves = arch::_mm_packus_epi32(
                arch::_mm256_castsi256_si128(result),
                arch::_mm256_extracti128_si256::<1>(result),
            );
            arch::_mm_storeu_si128(destination.add(index).cast(), halves);
        }
        index += 8;
    }

    for index in index..count {
        // SAFETY: cleanup stays inside the spans and uses unaligned accesses.
        unsafe {
            destination
                .add(index)
                .write_unaligned(Bf16::from_f32(source.add(index).read_unaligned()));
        }
    }

    false
}

/// # Safety
/// AVX2 is present; source holds `count` BF16 elements and destination has `count`
/// exclusive F32 slots. Neither pointer needs alignment.
#[target_feature(enable = "avx2")]
pub(in crate::ops::cast) unsafe fn widen_bf16(
    source: *const u8,
    destination: *mut u8,
    count: usize,
) -> bool {
    let source = source.cast::<Bf16>();
    let destination = destination.cast::<f32>();

    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight initialized BF16 inputs and eight exclusive F32 outputs are in bounds.
        unsafe {
            let halves = arch::_mm_loadu_si128(source.add(index).cast());
            let widened = arch::_mm256_slli_epi32::<16>(arch::_mm256_cvtepu16_epi32(halves));
            arch::_mm256_storeu_ps(destination.add(index), arch::_mm256_castsi256_ps(widened));
        }
        index += 8;
    }

    for index in index..count {
        // SAFETY: cleanup stays inside the spans and uses unaligned accesses.
        unsafe {
            destination
                .add(index)
                .write_unaligned(source.add(index).read_unaligned().to_f32());
        }
    }

    false
}
