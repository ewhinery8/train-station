//! Force-only AVX2 raw-bit pack copies; callers capture selection before helpers run.

use std::cell::Cell;

use crate::runtime::CpuFeatures;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    /// Vector blocks this thread's copies moved. Selection is per thread and serial packs
    /// run on the caller's thread, so a test observes only its own packs.
    #[cfg(test)]
    static VECTOR_BLOCKS: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn with_native_packing<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENABLED.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(ENABLED.with(|enabled| enabled.replace(true)));
    body()
}

#[inline]
pub(crate) fn selected(features: CpuFeatures) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        ENABLED.with(Cell::get) && features.avx2() && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = features;
        false
    }
}

/// # Safety
/// AVX2 is permitted and supported. Every source element in the strided run is
/// initialized and destination owns `count` elements disjoint from the source.
/// Returns false without accessing memory for unsupported widths/offsets.
#[inline]
pub(crate) unsafe fn copy<T: Copy>(
    source: *const u8,
    destination: *mut T,
    (count, stride): (usize, isize),
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let width = size_of::<T>();
        let Ok(step) = i32::try_from(stride) else {
            return false;
        };

        if !matches!(width, 4 | 8) || step.checked_mul(7).is_none() {
            return false;
        }

        // SAFETY: caller proves all logical element accesses and AVX2 eligibility;
        // checked offsets fit the signed gather index and no inactive lane reads.
        unsafe { copy_avx2::<T>(source, destination.cast::<u8>(), (count, stride)) };
        true
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (source, destination, count, stride);
        false
    }
}

/// # Safety
/// Same live-run, exclusive-destination and feature contract as `copy`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2<T: Copy>(
    source: *const u8,
    destination: *mut u8,
    (count, stride): (usize, isize),
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm_i32gather_epi32, _mm_setr_epi32, _mm_storeu_si128, _mm256_i32gather_epi32,
        _mm256_i32gather_epi64, _mm256_loadu_si256, _mm256_setr_epi32, _mm256_storeu_si256,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm_i32gather_epi32, _mm_setr_epi32, _mm_storeu_si128, _mm256_i32gather_epi32,
        _mm256_i32gather_epi64, _mm256_loadu_si256, _mm256_setr_epi32, _mm256_storeu_si256,
    };
    let width = size_of::<T>();
    let step = stride as i32;
    let mut cursor = 0;
    #[cfg(test)]
    let mut blocks = 0;

    // SAFETY: each full block reads exactly its live elements; unaligned loads
    // and stores preserve all raw bits, including signed NaNs and subnormals.
    unsafe {
        if stride == width as isize {
            let lanes = 32 / width;
            while cursor + lanes <= count {
                let value = _mm256_loadu_si256(source.add(cursor * width).cast());
                _mm256_storeu_si256(destination.add(cursor * width).cast(), value);
                cursor += lanes;
                #[cfg(test)]
                {
                    blocks += 1;
                }
            }
        } else if width == 4 {
            let offsets = _mm256_setr_epi32(
                0,
                step,
                step * 2,
                step * 3,
                step * 4,
                step * 5,
                step * 6,
                step * 7,
            );

            while cursor + 8 <= count {
                let start = source.wrapping_offset((cursor as isize).wrapping_mul(stride));
                let value = _mm256_i32gather_epi32::<1>(start.cast(), offsets);
                _mm256_storeu_si256(destination.add(cursor * 4).cast(), value);
                cursor += 8;
                #[cfg(test)]
                {
                    blocks += 1;
                }
            }

            if cursor + 4 <= count {
                let offsets = _mm_setr_epi32(0, step, step * 2, step * 3);
                let start = source.wrapping_offset((cursor as isize).wrapping_mul(stride));
                let value = _mm_i32gather_epi32::<1>(start.cast(), offsets);
                _mm_storeu_si128(destination.add(cursor * 4).cast(), value);
                cursor += 4;
                #[cfg(test)]
                {
                    blocks += 1;
                }
            }
        } else {
            let offsets = _mm_setr_epi32(0, step, step * 2, step * 3);
            while cursor + 4 <= count {
                let start = source.wrapping_offset((cursor as isize).wrapping_mul(stride));
                let value = _mm256_i32gather_epi64::<1>(start.cast(), offsets);
                _mm256_storeu_si256(destination.add(cursor * 8).cast(), value);
                cursor += 4;
                #[cfg(test)]
                {
                    blocks += 1;
                }
            }
        }

        for index in cursor..count {
            let start = source.wrapping_offset((index as isize).wrapping_mul(stride));
            std::ptr::copy_nonoverlapping(start, destination.add(index * width), width);
        }
    }

    #[cfg(test)]
    VECTOR_BLOCKS.with(|total| total.set(total.get() + blocks));
}

#[cfg(test)]
mod tests;
