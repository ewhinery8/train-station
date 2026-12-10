//! Contiguous window adds. One IEEE add per lane, no FMA and no reassociation.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_add_pd, _mm_add_ps, _mm_loadu_pd, _mm_loadu_ps, _mm_storeu_pd, _mm_storeu_ps,
    _mm256_add_pd, _mm256_add_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_storeu_pd,
    _mm256_storeu_ps,
};

/// Adds `count` contiguous lanes of `lane_bytes` (4 or 8). AVX2 when `avx2` is set,
/// otherwise SSE2. The tail uses the same scalar add as the portable path.
///
/// # Safety
///
/// `bases` each address `lanes.0` lanes of `lanes.1` bytes (4 or 8), may be unaligned,
/// and do not overlap. The selected ISA is enabled on this host.
#[cfg(target_arch = "x86_64")]
pub(in crate::ops::unfold) unsafe fn add_contiguous(
    bases: (*mut u8, *const u8),
    lanes: (usize, usize),
    avx2: bool,
) {
    let (destination, source) = bases;
    let (count, lane_bytes) = lanes;

    // SAFETY: the caller proved the span, disjointness and the ISA.
    unsafe {
        if lane_bytes == 4 {
            let destination = destination.cast::<f32>();
            let source = source.cast::<f32>();
            if avx2 {
                add_f32_avx2(destination, source, count);
            } else {
                add_f32_sse(destination, source, count);
            }
        } else {
            let destination = destination.cast::<f64>();
            let source = source.cast::<f64>();
            if avx2 {
                add_f64_avx2(destination, source, count);
            } else {
                add_f64_sse(destination, source, count);
            }
        }
    }
}

/// # Safety
/// As [`add_contiguous`] for `f32`, with AVX2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_f32_avx2(destination: *mut f32, source: *const f32, count: usize) {
    let mut index = 0;
    while index + 8 <= count {
        // SAFETY: eight in-range lanes. Loads and stores are unaligned.
        unsafe {
            let sum = _mm256_add_ps(
                _mm256_loadu_ps(destination.add(index)),
                _mm256_loadu_ps(source.add(index)),
            );
            _mm256_storeu_ps(destination.add(index), sum);
        }
        index += 8;
    }

    if index + 4 <= count {
        // SAFETY: four in-range lanes. AVX2 includes this SSE add.
        unsafe {
            let sum = _mm_add_ps(
                _mm_loadu_ps(destination.add(index)),
                _mm_loadu_ps(source.add(index)),
            );
            _mm_storeu_ps(destination.add(index), sum);
        }
        index += 4;
    }

    while index < count {
        // SAFETY: the remaining lanes are in range.
        unsafe {
            let slot = destination.add(index);
            slot.write_unaligned(slot.read_unaligned() + source.add(index).read_unaligned());
        }
        index += 1;
    }
}

/// # Safety
/// As [`add_contiguous`] for `f32`, with SSE2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_f32_sse(destination: *mut f32, source: *const f32, count: usize) {
    let mut index = 0;
    while index + 4 <= count {
        // SAFETY: four in-range lanes.
        unsafe {
            let sum = _mm_add_ps(
                _mm_loadu_ps(destination.add(index)),
                _mm_loadu_ps(source.add(index)),
            );
            _mm_storeu_ps(destination.add(index), sum);
        }
        index += 4;
    }

    while index < count {
        // SAFETY: the remaining lanes are in range.
        unsafe {
            let slot = destination.add(index);
            slot.write_unaligned(slot.read_unaligned() + source.add(index).read_unaligned());
        }
        index += 1;
    }
}

/// # Safety
/// As [`add_contiguous`] for `f64`, with AVX2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_f64_avx2(destination: *mut f64, source: *const f64, count: usize) {
    let mut index = 0;
    while index + 4 <= count {
        // SAFETY: four in-range lanes.
        unsafe {
            let sum = _mm256_add_pd(
                _mm256_loadu_pd(destination.add(index)),
                _mm256_loadu_pd(source.add(index)),
            );
            _mm256_storeu_pd(destination.add(index), sum);
        }
        index += 4;
    }

    if index + 2 <= count {
        // SAFETY: two in-range lanes.
        unsafe {
            let sum = _mm_add_pd(
                _mm_loadu_pd(destination.add(index)),
                _mm_loadu_pd(source.add(index)),
            );
            _mm_storeu_pd(destination.add(index), sum);
        }
        index += 2;
    }

    while index < count {
        // SAFETY: the remaining lanes are in range.
        unsafe {
            let slot = destination.add(index);
            slot.write_unaligned(slot.read_unaligned() + source.add(index).read_unaligned());
        }
        index += 1;
    }
}

/// # Safety
/// As [`add_contiguous`] for `f64`, with SSE2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_f64_sse(destination: *mut f64, source: *const f64, count: usize) {
    let mut index = 0;
    while index + 2 <= count {
        // SAFETY: two in-range lanes.
        unsafe {
            let sum = _mm_add_pd(
                _mm_loadu_pd(destination.add(index)),
                _mm_loadu_pd(source.add(index)),
            );
            _mm_storeu_pd(destination.add(index), sum);
        }
        index += 2;
    }

    while index < count {
        // SAFETY: the remaining lanes are in range.
        unsafe {
            let slot = destination.add(index);
            slot.write_unaligned(slot.read_unaligned() + source.add(index).read_unaligned());
        }
        index += 1;
    }
}
