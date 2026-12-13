//! Bit-exact F32 <-> F64 conversion: scalar rules and the vector bodies of each ISA.
//!
//! Widening is exact. Narrowing rounds to nearest even and overflows to infinity.
//! A NaN keeps its sign, gains the quiet bit and keeps the top bits of its payload;
//! the scalar path writes those bits explicitly rather than trusting an `as` cast.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;

const F32_SIGN: u32 = 0x8000_0000;
const F32_QUIET: u32 = 0x7FC0_0000;
const F32_MANTISSA: u32 = 0x007F_FFFF;
const F64_QUIET: u64 = 0x7FF8_0000_0000_0000;
const F64_MANTISSA: u64 = 0x000F_FFFF_FFFF_FFFF;

/// `f64` of `value`: `sign | 0x7FF8_0000_0000_0000 | (payload << 29)` for a NaN.
#[inline(always)]
pub(super) fn widen(value: f32) -> f64 {
    if value.is_nan() {
        let bits = value.to_bits();
        let sign = u64::from(bits & F32_SIGN) << 32;
        let payload = u64::from(bits & F32_MANTISSA) << 29;
        f64::from_bits(sign | F64_QUIET | payload)
    } else {
        f64::from(value)
    }
}

/// `f32` of `value`, ties to even: `sign | 0x7FC0_0000 | (payload >> 29)` for a NaN.
#[inline(always)]
pub(super) fn narrow(value: f64) -> f32 {
    if value.is_nan() {
        let bits = value.to_bits();
        let sign = ((bits >> 32) as u32) & F32_SIGN;
        let payload = ((bits & F64_MANTISSA) >> 29) as u32;
        f32::from_bits(sign | F32_QUIET | payload)
    } else {
        value as f32
    }
}

/// Which conversion a kernel runs.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Direction {
    Widen,
    Narrow,
}

/// Instruction set of one conversion body.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Body {
    Scalar,
    Sse,
    Avx2,
    Avx512,
}

/// Convert `count` packed elements. `masked` selects a masked vector tail on AVX2 and
/// AVX-512; every other body finishes with scalar elements.
///
/// # Safety
/// `source` addresses `count` initialized elements of the source type, `destination`
/// `count` exclusive slots of the destination type, and the host has the body's ISA.
pub(super) unsafe fn convert_range(
    kind: (Body, Direction),
    ends: (*const u8, *mut u8),
    count: (usize, bool),
) {
    let (body, direction) = kind;
    let (source, destination) = ends;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (count, masked) = count;
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (count, _) = count;

    // SAFETY: the caller proved the spans and the ISA.
    unsafe {
        match (body, direction) {
            (Body::Scalar, Direction::Widen) => {
                widen_scalar(source.cast(), destination.cast(), (0, count))
            }
            (Body::Scalar, Direction::Narrow) => {
                narrow_scalar(source.cast(), destination.cast(), (0, count))
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Sse, Direction::Widen) => widen_sse(source.cast(), destination.cast(), count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Sse, Direction::Narrow) => narrow_sse(source.cast(), destination.cast(), count),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Avx2, Direction::Widen) => {
                widen_avx2(source.cast(), destination.cast(), (count, masked))
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Avx2, Direction::Narrow) => {
                narrow_avx2(source.cast(), destination.cast(), (count, masked))
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Avx512, Direction::Widen) => {
                widen_avx512(source.cast(), destination.cast(), (count, masked))
            }

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            (Body::Avx512, Direction::Narrow) => {
                narrow_avx512(source.cast(), destination.cast(), (count, masked))
            }

            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            (_, Direction::Widen) => widen_scalar(source.cast(), destination.cast(), (0, count)),
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            (_, Direction::Narrow) => narrow_scalar(source.cast(), destination.cast(), (0, count)),
        }
    }
}

/// # Safety
/// `source[from..to]` is initialized and `destination[from..to]` exclusive.
#[inline(always)]
pub(super) unsafe fn widen_scalar(
    source: *const f32,
    destination: *mut f64,
    range: (usize, usize),
) {
    for index in range.0..range.1 {
        // SAFETY: `index < to`, inside the caller's spans; sources may be unaligned views.
        unsafe {
            destination
                .add(index)
                .write_unaligned(widen(source.add(index).read_unaligned()))
        };
    }
}

/// # Safety
/// `source[from..to]` is initialized and `destination[from..to]` exclusive.
#[inline(always)]
pub(super) unsafe fn narrow_scalar(
    source: *const f64,
    destination: *mut f32,
    range: (usize, usize),
) {
    for index in range.0..range.1 {
        // SAFETY: `index < to`, inside the caller's spans; sources may be unaligned views.
        unsafe {
            destination
                .add(index)
                .write_unaligned(narrow(source.add(index).read_unaligned()))
        };
    }
}

/// # Safety
/// SSE2 is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn widen_sse(source: *const f32, destination: *mut f64, count: usize) {
    let mut index = 0;
    while index + 4 <= count {
        // SAFETY: four f32 in, four f64 out, inside the spans.
        unsafe {
            let values = arch::_mm_loadu_ps(source.add(index));
            let low = arch::_mm_cvtps_pd(values);
            let high = arch::_mm_cvtps_pd(arch::_mm_movehl_ps(values, values));
            arch::_mm_storeu_pd(destination.add(index), low);
            arch::_mm_storeu_pd(destination.add(index + 2), high);
        }
        index += 4;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { widen_scalar(source, destination, (index, count)) };
}

/// # Safety
/// SSE2 is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn narrow_sse(source: *const f64, destination: *mut f32, count: usize) {
    let mut index = 0;
    while index + 4 <= count {
        // SAFETY: four f64 in, four f32 out, inside the spans.
        unsafe {
            let low = arch::_mm_cvtpd_ps(arch::_mm_loadu_pd(source.add(index)));
            let high = arch::_mm_cvtpd_ps(arch::_mm_loadu_pd(source.add(index + 2)));
            arch::_mm_storeu_ps(destination.add(index), arch::_mm_movelh_ps(low, high));
        }
        index += 4;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { narrow_scalar(source, destination, (index, count)) };
}

/// Mask of the first `lanes` of eight 32-bit lanes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn first_lanes(lanes: usize) -> [i32; 8] {
    std::array::from_fn(|lane| if lane < lanes { -1 } else { 0 })
}

/// # Safety
/// AVX2 is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn widen_avx2(source: *const f32, destination: *mut f64, count: (usize, bool)) {
    let (count, masked) = count;
    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight f32 in, eight f64 out, inside the spans.
        unsafe {
            let values = arch::_mm256_loadu_ps(source.add(index));
            let low = arch::_mm256_cvtps_pd(arch::_mm256_castps256_ps128(values));
            let high = arch::_mm256_cvtps_pd(arch::_mm256_extractf128_ps::<1>(values));
            arch::_mm256_storeu_pd(destination.add(index), low);
            arch::_mm256_storeu_pd(destination.add(index + 4), high);
        }
        index += 8;
    }

    let rest = count - index;
    if masked && rest > 0 {
        let lanes = first_lanes(rest);
        let low_lanes = first_lanes(rest.min(4));
        let high_lanes = first_lanes(rest.saturating_sub(4));

        // SAFETY: the masks name exactly the remaining elements.
        unsafe {
            let mask = arch::_mm256_loadu_si256(lanes.as_ptr().cast());
            let values = arch::_mm256_maskload_ps(source.add(index), mask);
            let low = arch::_mm256_cvtps_pd(arch::_mm256_castps256_ps128(values));
            let high = arch::_mm256_cvtps_pd(arch::_mm256_extractf128_ps::<1>(values));
            let low_mask = wide_mask(&low_lanes);
            let high_mask = wide_mask(&high_lanes);
            arch::_mm256_maskstore_pd(destination.add(index), low_mask, low);
            arch::_mm256_maskstore_pd(destination.add(index + 4), high_mask, high);
        }
        return;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { widen_scalar(source, destination, (index, count)) };
}

/// 64-bit lane mask for the first four 32-bit lanes of `lanes`.
///
/// # Safety
/// AVX2 is present.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn wide_mask(lanes: &[i32; 8]) -> arch::__m256i {
    // SAFETY: AVX2 sign extension of four 32-bit mask lanes read from a local array.
    unsafe { arch::_mm256_cvtepi32_epi64(arch::_mm_loadu_si128(lanes.as_ptr().cast())) }
}

/// # Safety
/// AVX2 is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn narrow_avx2(source: *const f64, destination: *mut f32, count: (usize, bool)) {
    let (count, masked) = count;
    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight f64 in, eight f32 out, inside the spans.
        unsafe {
            let low = arch::_mm256_cvtpd_ps(arch::_mm256_loadu_pd(source.add(index)));
            let high = arch::_mm256_cvtpd_ps(arch::_mm256_loadu_pd(source.add(index + 4)));
            let both = arch::_mm256_insertf128_ps::<1>(arch::_mm256_castps128_ps256(low), high);
            arch::_mm256_storeu_ps(destination.add(index), both);
        }
        index += 8;
    }

    let rest = count - index;
    if masked && rest > 0 {
        let lanes = first_lanes(rest);
        let low_lanes = first_lanes(rest.min(4));
        let high_lanes = first_lanes(rest.saturating_sub(4));

        // SAFETY: the masks name exactly the remaining elements.
        unsafe {
            let low = arch::_mm256_cvtpd_ps(arch::_mm256_maskload_pd(
                source.add(index),
                wide_mask(&low_lanes),
            ));
            let high = arch::_mm256_cvtpd_ps(arch::_mm256_maskload_pd(
                source.add(index + 4),
                wide_mask(&high_lanes),
            ));
            let both = arch::_mm256_insertf128_ps::<1>(arch::_mm256_castps128_ps256(low), high);
            let mask = arch::_mm256_loadu_si256(lanes.as_ptr().cast());
            arch::_mm256_maskstore_ps(destination.add(index), mask, both);
        }
        return;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { narrow_scalar(source, destination, (index, count)) };
}

/// # Safety
/// AVX-512F is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn widen_avx512(source: *const f32, destination: *mut f64, count: (usize, bool)) {
    let (count, masked) = count;
    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight f32 in, eight f64 out, inside the spans.
        unsafe {
            let values = arch::_mm256_loadu_ps(source.add(index));
            arch::_mm512_storeu_pd(destination.add(index), arch::_mm512_cvtps_pd(values));
        }
        index += 8;
    }

    let rest = count - index;
    if masked && rest > 0 {
        let mask = ((1u16 << rest) - 1) as arch::__mmask16;

        // SAFETY: the mask names exactly the remaining elements.
        unsafe {
            let values =
                arch::_mm512_castps512_ps256(arch::_mm512_maskz_loadu_ps(mask, source.add(index)));
            arch::_mm512_mask_storeu_pd(
                destination.add(index),
                mask as arch::__mmask8,
                arch::_mm512_cvtps_pd(values),
            );
        }
        return;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { widen_scalar(source, destination, (index, count)) };
}

/// # Safety
/// AVX-512F is present; the spans of [`convert_range`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn narrow_avx512(source: *const f64, destination: *mut f32, count: (usize, bool)) {
    let (count, masked) = count;
    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight f64 in, eight f32 out, inside the spans.
        unsafe {
            let values = arch::_mm512_cvtpd_ps(arch::_mm512_loadu_pd(source.add(index)));
            arch::_mm256_storeu_ps(destination.add(index), values);
        }
        index += 8;
    }

    let rest = count - index;
    if masked && rest > 0 {
        let mask = ((1u16 << rest) - 1) as arch::__mmask8;

        // SAFETY: the mask names exactly the remaining elements.
        unsafe {
            let values =
                arch::_mm512_cvtpd_ps(arch::_mm512_maskz_loadu_pd(mask, source.add(index)));
            arch::_mm512_mask_storeu_ps(
                destination.add(index),
                mask as arch::__mmask16,
                arch::_mm512_castps256_ps512(values),
            );
        }
        return;
    }

    // SAFETY: the remaining elements are inside the spans.
    unsafe { narrow_scalar(source, destination, (index, count)) };
}
