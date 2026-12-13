//! AVX2 interleaved pairs with the same two ascending-K FMA steps as scalar.

#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_permute_pd,
    _mm256_permute_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_pd, _mm256_setr_ps,
    _mm256_setzero_pd, _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_xor_pd,
    _mm256_xor_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_permute_pd,
    _mm256_permute_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_pd, _mm256_setr_ps,
    _mm256_setzero_pd, _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm256_xor_pd,
    _mm256_xor_ps,
};

use super::{COLUMNS, Work};
/// # Safety
/// AVX2/FMA enabled. All logical input starts and the exclusive 2x4 output tile are valid.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::min_ident_chars, clippy::too_many_arguments)]
pub(super) unsafe fn tile(
    work: &Work<'_>,
    (left_base, right_base): (usize, usize),
    (row, col, rows, columns): (usize, usize, usize, usize),
    output: *mut u8,
    width: usize,
) {
    let (lr, lk) = crate::ops::matmul::kernels::gemm::setup::left_matrix_strides(
        work.left_layout,
        work.axes.left_vector,
    );
    let (rn, rk) = crate::ops::matmul::kernels::gemm::setup::right_matrix_strides(
        work.right_layout,
        work.axes.right_vector,
    );

    // SAFETY: caller validated the complete input/output tile and feature contract.
    unsafe {
        if width == 8 {
            let mut sums = [_mm256_setzero_ps(); 2];
            let sign = _mm256_setr_ps(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);

            for k in 0..work.axes.k {
                let mut b = [0.0f32; 8];
                for j in 0..columns {
                    let off =
                        right_base.wrapping_add_signed((col + j) as isize * rn + k as isize * rk);
                    let value = work.right.add(off).cast::<crate::C64>().read_unaligned();
                    b[2 * j] = value.re;
                    b[2 * j + 1] = if work.conjugation.1 {
                        -value.im
                    } else {
                        value.im
                    };
                }

                let b = _mm256_loadu_ps(b.as_ptr());
                let swapped = _mm256_xor_ps(_mm256_permute_ps::<0xb1>(b), sign);

                for (i, sum) in sums.iter_mut().enumerate().take(rows) {
                    let off =
                        left_base.wrapping_add_signed((row + i) as isize * lr + k as isize * lk);
                    let a = work.left.add(off).cast::<crate::C64>().read_unaligned();
                    let first = _mm256_fmadd_ps(_mm256_set1_ps(a.re), b, *sum);
                    *sum = _mm256_fmadd_ps(
                        _mm256_set1_ps(if work.conjugation.0 { -a.im } else { a.im }),
                        swapped,
                        first,
                    );
                }
            }

            for (i, sum) in sums.into_iter().enumerate().take(rows) {
                _mm256_storeu_ps(output.add(i * COLUMNS * width).cast(), sum);
            }
        } else {
            let mut sums = [_mm256_setzero_pd(); 4];
            let sign = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);

            for k in 0..work.axes.k {
                let mut b = [0.0f64; 8];
                for j in 0..columns {
                    let off =
                        right_base.wrapping_add_signed((col + j) as isize * rn + k as isize * rk);
                    let value = work.right.add(off).cast::<crate::C128>().read_unaligned();
                    b[2 * j] = value.re;
                    b[2 * j + 1] = if work.conjugation.1 {
                        -value.im
                    } else {
                        value.im
                    };
                }

                let bs = [
                    _mm256_loadu_pd(b.as_ptr()),
                    _mm256_loadu_pd(b.as_ptr().add(4)),
                ];

                for i in 0..rows {
                    let off =
                        left_base.wrapping_add_signed((row + i) as isize * lr + k as isize * lk);
                    let a = work.left.add(off).cast::<crate::C128>().read_unaligned();
                    for j in 0..2 {
                        let swapped = _mm256_xor_pd(_mm256_permute_pd::<5>(bs[j]), sign);
                        let first = _mm256_fmadd_pd(_mm256_set1_pd(a.re), bs[j], sums[i * 2 + j]);
                        sums[i * 2 + j] = _mm256_fmadd_pd(
                            _mm256_set1_pd(if work.conjugation.0 { -a.im } else { a.im }),
                            swapped,
                            first,
                        );
                    }
                }
            }

            for i in 0..rows {
                for j in 0..2 {
                    _mm256_storeu_pd(
                        output.add((i * COLUMNS + j * 2) * width).cast(),
                        sums[i * 2 + j],
                    );
                }
            }
        }
    }
}
