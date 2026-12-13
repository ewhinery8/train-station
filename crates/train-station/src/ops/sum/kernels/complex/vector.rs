//! Interleaved AVX2 leaves with exactly the canonical component lane assignment.

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm256_add_pd, _mm256_add_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_setzero_pd,
    _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_pd, _mm256_add_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_setzero_pd,
    _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps,
};

use crate::ops::shared::canonical::reduce_blocks;
use crate::{C64, C128};

/// # Safety
/// AVX2 enabled; source covers `extent` initialized packed complex pairs of `width`
/// bytes and output is one exclusive complex pair. Zero extent reads no source bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row((source, output): (*const u8, *mut u8), extent: usize, width: usize) {
    // SAFETY: caller supplies complete initialized logical pairs, including scalar tails.
    unsafe {
        if width == 8 {
            let total = reduce_blocks((0, extent.div_ceil(1024)), |block| {
                let mut lanes = [C64::new(0.0, 0.0); 64];
                let start = block * 1024;
                let count = (extent - start).min(1024);

                for group in 0..16 {
                    let mut sum = _mm256_setzero_ps();
                    for row in 0..16 {
                        let at = row * 64 + group * 4;
                        if at + 4 <= count {
                            sum = _mm256_add_ps(
                                sum,
                                _mm256_loadu_ps(source.cast::<C64>().add(start + at).cast()),
                            );
                        } else if at < count {
                            let mut tail = [C64::new(0.0, 0.0); 4];
                            for (lane, value) in tail.iter_mut().enumerate().take(count - at) {
                                *value =
                                    source.cast::<C64>().add(start + at + lane).read_unaligned();
                            }
                            sum = _mm256_add_ps(sum, _mm256_loadu_ps(tail.as_ptr().cast()));
                        }
                    }

                    _mm256_storeu_ps(lanes.as_mut_ptr().add(group * 4).cast(), sum);
                }

                let mut half = 32;
                while half >= 4 {
                    for at in (0..half).step_by(4) {
                        let left = _mm256_loadu_ps(lanes.as_ptr().add(at).cast());
                        let right = _mm256_loadu_ps(lanes.as_ptr().add(at + half).cast());
                        _mm256_storeu_ps(
                            lanes.as_mut_ptr().add(at).cast(),
                            _mm256_add_ps(left, right),
                        );
                    }
                    half /= 2;
                }

                lanes[0] += lanes[2];
                lanes[1] += lanes[3];
                lanes[0] + lanes[1]
            });
            output.cast::<C64>().write_unaligned(total);
        } else {
            let total = reduce_blocks((0, extent.div_ceil(512)), |block| {
                let mut lanes = [C128::new(0.0, 0.0); 32];
                let start = block * 512;
                let count = (extent - start).min(512);

                for group in 0..16 {
                    let mut sum = _mm256_setzero_pd();
                    for row in 0..16 {
                        let at = row * 32 + group * 2;
                        if at + 2 <= count {
                            sum = _mm256_add_pd(
                                sum,
                                _mm256_loadu_pd(source.cast::<C128>().add(start + at).cast()),
                            );
                        } else if at < count {
                            let tail = [
                                source.cast::<C128>().add(start + at).read_unaligned(),
                                C128::new(0.0, 0.0),
                            ];
                            sum = _mm256_add_pd(sum, _mm256_loadu_pd(tail.as_ptr().cast()));
                        }
                    }

                    _mm256_storeu_pd(lanes.as_mut_ptr().add(group * 2).cast(), sum);
                }

                let mut half = 16;
                while half >= 2 {
                    for at in (0..half).step_by(2) {
                        let left = _mm256_loadu_pd(lanes.as_ptr().add(at).cast());
                        let right = _mm256_loadu_pd(lanes.as_ptr().add(at + half).cast());
                        _mm256_storeu_pd(
                            lanes.as_mut_ptr().add(at).cast(),
                            _mm256_add_pd(left, right),
                        );
                    }
                    half /= 2;
                }

                lanes[0] + lanes[1]
            });
            output.cast::<C128>().write_unaligned(total);
        }
    }
}
