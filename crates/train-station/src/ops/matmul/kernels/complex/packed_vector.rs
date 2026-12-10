//! Four independent complex rows: eight component accumulators, no split-K reduction.

#[cfg(target_arch = "x86")]
use std::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as arch;

use crate::dtype::{C64, C128};
use crate::ops::matmul::kernels::complex::packed::{COLUMNS, ROWS, Tile};

macro_rules! vector_tile {
    ($name:ident, $complex:ty, $real:ty, $features:literal,
     $load:ident, $store:ident, $splat:ident, $zero:ident, $fma:ident) => {
        /// # Safety
        /// Host features match the target, the tile has a full vector of logical columns,
        /// its split panels are initialized, and sums are exclusive.
        #[target_feature(enable = $features)]
        unsafe fn $name<const ACTIVE_ROWS: usize>(tile: Tile<'_, $complex>) {
            let mut real = [0.0 as $real; ROWS * COLUMNS];
            let mut imaginary = [0.0 as $real; ROWS * COLUMNS];

            for row in 0..ACTIVE_ROWS {
                for column in 0..tile.columns {
                    let index = row * COLUMNS + column;
                    real[index] = tile.sums[index].re;
                    imaginary[index] = tile.sums[index].im;
                }
            }

            // SAFETY: the caller proves all panel ranges and target features. Temporary
            // component arrays cover every register; only logical rows/columns reach output.
            unsafe {
                let mut real_sums = [arch::$zero(); ACTIVE_ROWS];
                let mut imaginary_sums = [arch::$zero(); ACTIVE_ROWS];

                for (row, (real_sum, imaginary_sum)) in
                    real_sums.iter_mut().zip(&mut imaginary_sums).enumerate()
                {
                    *real_sum = arch::$load(real.as_ptr().add(row * COLUMNS));
                    *imaginary_sum = arch::$load(imaginary.as_ptr().add(row * COLUMNS));
                }

                for inner in 0..tile.count {
                    let right_real = arch::$load(tile.right.0.add(inner * tile.strides.1));
                    let right_imaginary = arch::$load(tile.right.1.add(inner * tile.strides.1));
                    for (row, (real_sum, imaginary_sum)) in
                        real_sums.iter_mut().zip(&mut imaginary_sums).enumerate()
                    {
                        let left_real =
                            arch::$splat(tile.left.0.add(inner * tile.strides.0 + row).read());
                        let left_imaginary = tile.left.1.add(inner * tile.strides.0 + row).read();
                        *real_sum = arch::$fma(
                            arch::$splat(-left_imaginary),
                            right_imaginary,
                            arch::$fma(left_real, right_real, *real_sum),
                        );
                        *imaginary_sum = arch::$fma(
                            arch::$splat(left_imaginary),
                            right_real,
                            arch::$fma(left_real, right_imaginary, *imaginary_sum),
                        );
                    }
                }

                for (row, (real_sum, imaginary_sum)) in
                    real_sums.into_iter().zip(imaginary_sums).enumerate()
                {
                    arch::$store(real.as_mut_ptr().add(row * COLUMNS), real_sum);
                    arch::$store(imaginary.as_mut_ptr().add(row * COLUMNS), imaginary_sum);
                }
            }

            for row in 0..ACTIVE_ROWS {
                for column in 0..tile.columns {
                    let index = row * COLUMNS + column;
                    tile.sums[index] = <$complex>::new(real[index], imaginary[index]);
                }
            }
        }
    };
}

macro_rules! dispatch_tile {
    ($isa:ident, $tile:ident, $sse:ident, $avx:ident) => {
        // SAFETY: the wrapper's feature and span contract covers the chosen tile body.
        unsafe {
            match ($isa, $tile.rows) {
                (1, 1) => $sse::<1>($tile),
                (1, 2) => $sse::<2>($tile),
                (1, 3) => $sse::<3>($tile),
                (1, _) => $sse::<4>($tile),
                (_, 1) => $avx::<1>($tile),
                (_, 2) => $avx::<2>($tile),
                (_, 3) => $avx::<3>($tile),
                (_, _) => $avx::<4>($tile),
            }
        }
    };
}

vector_tile!(
    sse_c64,
    C64,
    f32,
    "sse2,fma",
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_set1_ps,
    _mm_setzero_ps,
    _mm_fmadd_ps
);
vector_tile!(
    sse_c128,
    C128,
    f64,
    "sse2,fma",
    _mm_loadu_pd,
    _mm_storeu_pd,
    _mm_set1_pd,
    _mm_setzero_pd,
    _mm_fmadd_pd
);
vector_tile!(
    avx2_c64,
    C64,
    f32,
    "avx2,fma",
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_setzero_ps,
    _mm256_fmadd_ps
);
vector_tile!(
    avx2_c128,
    C128,
    f64,
    "avx2,fma",
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_setzero_pd,
    _mm256_fmadd_pd
);

/// # Safety
/// ISA 1 requires SSE2/FMA and four columns; ISA 2 requires AVX2/FMA and eight columns.
/// Both split panels are initialized and sums are exclusive.
pub(super) unsafe fn c64<const ISA: u8>(tile: Tile<'_, C64>) {
    dispatch_tile!(ISA, tile, sse_c64, avx2_c64)
}

/// # Safety
/// ISA 1 requires SSE2/FMA and two columns; ISA 2 requires AVX2/FMA and four columns.
/// Both split panels are initialized and sums are exclusive.
pub(super) unsafe fn c128<const ISA: u8>(tile: Tile<'_, C128>) {
    dispatch_tile!(ISA, tile, sse_c128, avx2_c128)
}
