//! Interleaved AVX2 arithmetic. No contraction: each component primitive rounds once.

#![allow(clippy::min_ident_chars)]
#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm256_add_pd, _mm256_add_ps, _mm256_addsub_pd, _mm256_addsub_ps, _mm256_loadu_pd,
    _mm256_loadu_ps, _mm256_movedup_pd, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_pd,
    _mm256_mul_ps, _mm256_permute_pd, _mm256_permute_ps, _mm256_set1_pd, _mm256_set1_ps,
    _mm256_storeu_pd, _mm256_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_pd, _mm256_add_ps, _mm256_addsub_pd, _mm256_addsub_ps, _mm256_loadu_pd,
    _mm256_loadu_ps, _mm256_movedup_pd, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_pd,
    _mm256_mul_ps, _mm256_permute_pd, _mm256_permute_ps, _mm256_set1_pd, _mm256_set1_ps,
    _mm256_storeu_pd, _mm256_storeu_ps,
};

/// # Safety
/// AVX2 is enabled and each range names initialized packed input pairs and exclusive output
/// pairs of the given width. Square needs only the first input; tails remain with the caller.
#[target_feature(enable = "avx2")]
pub(in crate::ops::shared) unsafe fn run<const OP: u8>(
    bases: ([*const u8; 3], *mut u8),
    offsets: [isize; 3],
    (start, end, width): (usize, usize, usize),
) -> usize {
    let ([left, right, _], output) = bases;
    let lanes = 32 / width;
    let count = (end - start) / lanes * lanes;

    for index in (start..start + count).step_by(lanes) {
        // SAFETY: the complete register lies within the validated logical pair range.
        unsafe {
            let lp = left.offset(offsets[0]).add(index * width);
            let rp = if OP == 4 {
                lp
            } else {
                right.offset(offsets[1]).add(index * width)
            };
            let out = output.add(index * width);

            if width == 8 {
                let a = _mm256_loadu_ps(lp.cast());
                let b = _mm256_loadu_ps(rp.cast());
                let value = match OP {
                    0 | 1 => {
                        let scale = _mm256_set1_ps(if OP == 0 { 1.0 } else { -1.0 });
                        let scaled = _mm256_addsub_ps(
                            _mm256_mul_ps(scale, b),
                            _mm256_mul_ps(_mm256_set1_ps(0.0), _mm256_permute_ps::<0xb1>(b)),
                        );
                        _mm256_add_ps(a, scaled)
                    }
                    _ => {
                        let re = _mm256_moveldup_ps(a);
                        let im = _mm256_movehdup_ps(a);
                        _mm256_addsub_ps(
                            _mm256_mul_ps(re, b),
                            _mm256_mul_ps(im, _mm256_permute_ps::<0xb1>(b)),
                        )
                    }
                };

                _mm256_storeu_ps(out.cast(), value);
            } else {
                let a = _mm256_loadu_pd(lp.cast());
                let b = _mm256_loadu_pd(rp.cast());
                let value = match OP {
                    0 | 1 => {
                        let scale = _mm256_set1_pd(if OP == 0 { 1.0 } else { -1.0 });
                        let scaled = _mm256_addsub_pd(
                            _mm256_mul_pd(scale, b),
                            _mm256_mul_pd(_mm256_set1_pd(0.0), _mm256_permute_pd::<0x5>(b)),
                        );
                        _mm256_add_pd(a, scaled)
                    }
                    _ => {
                        let re = _mm256_movedup_pd(a);
                        let im = _mm256_permute_pd::<0xf>(a);
                        _mm256_addsub_pd(
                            _mm256_mul_pd(re, b),
                            _mm256_mul_pd(im, _mm256_permute_pd::<0x5>(b)),
                        )
                    }
                };

                _mm256_storeu_pd(out.cast(), value);
            }
        }
    }

    count
}
