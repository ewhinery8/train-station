//! 256-bit AVX2+FMA vector operations for the two GEMM float widths.
//!
//! The live, padded-pack and one-column kernels are written once over [`Avx2Lanes`] and
//! compiled for F32 (eight lanes) and F64 (four lanes). In a multi-column product each lane
//! is one output's ascending-K chain, so the vector width never changes a result bit. A
//! one-column product assigns its terms to lanes by the canonical sum tree instead.

use super::column_avx2::ACCUMULATORS;
use crate::ops::shared::arch;

/// Head masks for F32 lanes: entry `8 - lanes` starts a mask of `lanes` set lanes.
static HEAD_F32: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

/// Head masks for F64 lanes: entry `4 - lanes` starts a mask of `lanes` set lanes.
static HEAD_F64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];

/// Vectors in the widest square a register transpose takes: one per lane of F32.
pub(in crate::ops::matmul) const SQUARE: usize = 8;

/// A GEMM float as 256-bit vectors.
///
/// # Safety
/// Every method requires AVX2 and FMA3 to be enabled in the function it is inlined into.
/// Pointer methods also require the lanes they touch to be readable or writable; masked
/// methods touch only the selected lanes.
pub(in crate::ops::matmul) trait Avx2Lanes:
    Copy + Default + 'static
{
    type Vector: Copy;
    type Mask: Copy;
    /// Elements per vector.
    const LANES: usize;

    unsafe fn zero() -> Self::Vector;
    /// `-0.0` in every lane: the value a sum is unchanged by, signed zeros included.
    unsafe fn identity() -> Self::Vector;
    /// The first vector of a lane row: `+0.0` in its first lane, which a contraction starts
    /// from, and `-0.0` in the others.
    unsafe fn first() -> Self::Vector;
    unsafe fn load(source: *const Self) -> Self::Vector;
    unsafe fn store(dest: *mut Self, value: Self::Vector);
    /// Mask selecting the first `lanes` lanes, `1..=LANES`.
    unsafe fn head(lanes: usize) -> Self::Mask;
    /// Unselected lanes read as zero and are never dereferenced.
    unsafe fn load_head(source: *const Self, mask: Self::Mask) -> Self::Vector;
    unsafe fn store_head(dest: *mut Self, mask: Self::Mask, value: Self::Vector);
    unsafe fn broadcast(source: *const Self) -> Self::Vector;
    /// `left * right + sum` with one rounding per lane.
    unsafe fn fused(left: Self::Vector, right: Self::Vector, sum: Self::Vector) -> Self::Vector;
    /// Finished accumulators as published: F32 NaNs take the canonical bits, F64 is unchanged.
    unsafe fn publish(value: Self::Vector) -> Self::Vector;
    /// Lane-wise sum with one rounding per lane.
    unsafe fn add(left: Self::Vector, right: Self::Vector) -> Self::Vector;
    /// `value` in the lanes `mask` selects and `rest` in the others.
    unsafe fn select(mask: Self::Mask, value: Self::Vector, rest: Self::Vector) -> Self::Vector;
    /// The lanes summed by halves: the upper half is added onto the lower until one lane is
    /// left.
    unsafe fn fold(value: Self::Vector) -> Self;
    /// The transpose of a square of `LANES` vectors: lane `j` of result `i` is lane `i` of
    /// `rows[j]`. Entries from `LANES` on are unused.
    unsafe fn transpose(rows: [Self::Vector; SQUARE]) -> [Self::Vector; SQUARE];
}

impl Avx2Lanes for f32 {
    type Vector = arch::__m256;
    type Mask = arch::__m256i;
    const LANES: usize = 8;

    #[inline(always)]
    unsafe fn zero() -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_setzero_ps() }
    }

    #[inline(always)]
    unsafe fn identity() -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_set1_ps(-0.0) }
    }

    #[inline(always)]
    unsafe fn first() -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_setr_ps(0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0) }
    }

    #[inline(always)]
    unsafe fn load(source: *const f32) -> arch::__m256 {
        // SAFETY: the caller proves eight readable lanes.
        unsafe { arch::_mm256_loadu_ps(source) }
    }

    #[inline(always)]
    unsafe fn store(dest: *mut f32, value: arch::__m256) {
        // SAFETY: the caller proves eight writable lanes.
        unsafe { arch::_mm256_storeu_ps(dest, value) }
    }

    #[inline(always)]
    unsafe fn head(lanes: usize) -> arch::__m256i {
        debug_assert!((1..=8).contains(&lanes));
        // SAFETY: `8 - lanes` is in `0..8`, so the eight words read are inside the table.
        unsafe { arch::_mm256_loadu_si256(HEAD_F32.as_ptr().add(8 - lanes).cast()) }
    }

    #[inline(always)]
    unsafe fn load_head(source: *const f32, mask: arch::__m256i) -> arch::__m256 {
        // SAFETY: the caller proves the selected lanes; masked-off lanes are not read.
        unsafe { arch::_mm256_maskload_ps(source, mask) }
    }

    #[inline(always)]
    unsafe fn store_head(dest: *mut f32, mask: arch::__m256i, value: arch::__m256) {
        // SAFETY: the caller proves the selected lanes; masked-off lanes are not written.
        unsafe { arch::_mm256_maskstore_ps(dest, mask, value) }
    }

    #[inline(always)]
    unsafe fn broadcast(source: *const f32) -> arch::__m256 {
        // SAFETY: the caller proves one readable element.
        unsafe { arch::_mm256_broadcast_ss(&*source) }
    }

    #[inline(always)]
    unsafe fn fused(left: arch::__m256, right: arch::__m256, sum: arch::__m256) -> arch::__m256 {
        // SAFETY: the trait contract enables FMA3 in the caller.
        unsafe { arch::_mm256_fmadd_ps(left, right, sum) }
    }

    #[inline(always)]
    unsafe fn publish(value: arch::__m256) -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe {
            arch::_mm256_blendv_ps(
                value,
                arch::_mm256_set1_ps(crate::ops::matmul::finish::CANONICAL_NAN),
                arch::_mm256_cmp_ps::<{ arch::_CMP_UNORD_Q }>(value, value),
            )
        }
    }

    #[inline(always)]
    unsafe fn add(left: arch::__m256, right: arch::__m256) -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_add_ps(left, right) }
    }

    #[inline(always)]
    unsafe fn select(mask: arch::__m256i, value: arch::__m256, rest: arch::__m256) -> arch::__m256 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_blendv_ps(rest, value, arch::_mm256_castsi256_ps(mask)) }
    }

    #[inline(always)]
    unsafe fn fold(value: arch::__m256) -> f32 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe {
            let four = arch::_mm_add_ps(
                arch::_mm256_castps256_ps128(value),
                arch::_mm256_extractf128_ps::<1>(value),
            );
            let two = arch::_mm_add_ps(four, arch::_mm_movehl_ps(four, four));
            arch::_mm_cvtss_f32(arch::_mm_add_ss(two, arch::_mm_shuffle_ps::<1>(two, two)))
        }
    }

    #[inline(always)]
    unsafe fn transpose(rows: [arch::__m256; SQUARE]) -> [arch::__m256; SQUARE] {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe {
            // Pairs of rows interleaved, then pairs of pairs: each vector holds one column
            // of four rows in each half.
            let mut quads = [arch::_mm256_setzero_ps(); SQUARE];
            for half in 0..2 {
                let base = 4 * half;
                let low = arch::_mm256_unpacklo_ps(rows[base], rows[base + 1]);
                let high = arch::_mm256_unpackhi_ps(rows[base], rows[base + 1]);
                let low_next = arch::_mm256_unpacklo_ps(rows[base + 2], rows[base + 3]);
                let high_next = arch::_mm256_unpackhi_ps(rows[base + 2], rows[base + 3]);
                quads[base] = arch::_mm256_shuffle_ps::<0x44>(low, low_next);
                quads[base + 1] = arch::_mm256_shuffle_ps::<0xEE>(low, low_next);
                quads[base + 2] = arch::_mm256_shuffle_ps::<0x44>(high, high_next);
                quads[base + 3] = arch::_mm256_shuffle_ps::<0xEE>(high, high_next);
            }

            let mut columns = [arch::_mm256_setzero_ps(); SQUARE];
            for index in 0..4 {
                columns[index] =
                    arch::_mm256_permute2f128_ps::<0x20>(quads[index], quads[index + 4]);
                columns[index + 4] =
                    arch::_mm256_permute2f128_ps::<0x31>(quads[index], quads[index + 4]);
            }
            columns
        }
    }
}

impl Avx2Lanes for f64 {
    type Vector = arch::__m256d;
    type Mask = arch::__m256i;
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn zero() -> arch::__m256d {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_setzero_pd() }
    }

    #[inline(always)]
    unsafe fn identity() -> arch::__m256d {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_set1_pd(-0.0) }
    }

    #[inline(always)]
    unsafe fn first() -> arch::__m256d {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_setr_pd(0.0, -0.0, -0.0, -0.0) }
    }

    #[inline(always)]
    unsafe fn load(source: *const f64) -> arch::__m256d {
        // SAFETY: the caller proves four readable lanes.
        unsafe { arch::_mm256_loadu_pd(source) }
    }

    #[inline(always)]
    unsafe fn store(dest: *mut f64, value: arch::__m256d) {
        // SAFETY: the caller proves four writable lanes.
        unsafe { arch::_mm256_storeu_pd(dest, value) }
    }

    #[inline(always)]
    unsafe fn head(lanes: usize) -> arch::__m256i {
        debug_assert!((1..=4).contains(&lanes));
        // SAFETY: `4 - lanes` is in `0..4`, so the four words read are inside the table.
        unsafe { arch::_mm256_loadu_si256(HEAD_F64.as_ptr().add(4 - lanes).cast()) }
    }

    #[inline(always)]
    unsafe fn load_head(source: *const f64, mask: arch::__m256i) -> arch::__m256d {
        // SAFETY: the caller proves the selected lanes; masked-off lanes are not read.
        unsafe { arch::_mm256_maskload_pd(source, mask) }
    }

    #[inline(always)]
    unsafe fn store_head(dest: *mut f64, mask: arch::__m256i, value: arch::__m256d) {
        // SAFETY: the caller proves the selected lanes; masked-off lanes are not written.
        unsafe { arch::_mm256_maskstore_pd(dest, mask, value) }
    }

    #[inline(always)]
    unsafe fn broadcast(source: *const f64) -> arch::__m256d {
        // SAFETY: the caller proves one readable element.
        unsafe { arch::_mm256_broadcast_sd(&*source) }
    }

    #[inline(always)]
    unsafe fn fused(
        left: arch::__m256d,
        right: arch::__m256d,
        sum: arch::__m256d,
    ) -> arch::__m256d {
        // SAFETY: the trait contract enables FMA3 in the caller.
        unsafe { arch::_mm256_fmadd_pd(left, right, sum) }
    }

    #[inline(always)]
    unsafe fn publish(value: arch::__m256d) -> arch::__m256d {
        value
    }

    #[inline(always)]
    unsafe fn add(left: arch::__m256d, right: arch::__m256d) -> arch::__m256d {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_add_pd(left, right) }
    }

    #[inline(always)]
    unsafe fn select(
        mask: arch::__m256i,
        value: arch::__m256d,
        rest: arch::__m256d,
    ) -> arch::__m256d {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe { arch::_mm256_blendv_pd(rest, value, arch::_mm256_castsi256_pd(mask)) }
    }

    #[inline(always)]
    unsafe fn fold(value: arch::__m256d) -> f64 {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe {
            let two = arch::_mm_add_pd(
                arch::_mm256_castpd256_pd128(value),
                arch::_mm256_extractf128_pd::<1>(value),
            );
            arch::_mm_cvtsd_f64(arch::_mm_add_sd(two, arch::_mm_unpackhi_pd(two, two)))
        }
    }

    #[inline(always)]
    unsafe fn transpose(rows: [arch::__m256d; SQUARE]) -> [arch::__m256d; SQUARE] {
        // SAFETY: the trait contract enables AVX in the caller.
        unsafe {
            let low = arch::_mm256_unpacklo_pd(rows[0], rows[1]);
            let high = arch::_mm256_unpackhi_pd(rows[0], rows[1]);
            let low_next = arch::_mm256_unpacklo_pd(rows[2], rows[3]);
            let high_next = arch::_mm256_unpackhi_pd(rows[2], rows[3]);

            let mut columns = [arch::_mm256_setzero_pd(); SQUARE];
            columns[0] = arch::_mm256_permute2f128_pd::<0x20>(low, low_next);
            columns[1] = arch::_mm256_permute2f128_pd::<0x20>(high, high_next);
            columns[2] = arch::_mm256_permute2f128_pd::<0x31>(low, low_next);
            columns[3] = arch::_mm256_permute2f128_pd::<0x31>(high, high_next);
            columns
        }
    }
}

/// A lane row before its first term: lane zero at `+0.0`, which a contraction starts from,
/// and every other lane at `-0.0`, which a sum is unchanged by.
///
/// # Safety
/// AVX is enabled in the caller.
#[inline(always)]
pub(in crate::ops::matmul) unsafe fn started<T: Avx2Lanes>() -> [T::Vector; ACCUMULATORS] {
    // SAFETY: the trait contract.
    unsafe {
        let mut sums = [T::identity(); ACCUMULATORS];
        sums[0] = T::first();
        sums
    }
}

/// Sums the accumulators by halves down to one lane.
///
/// # Safety
/// AVX2 is enabled in the caller.
#[inline(always)]
pub(in crate::ops::matmul) unsafe fn fold_accumulators<T: Avx2Lanes>(
    sums: [T::Vector; ACCUMULATORS],
) -> T {
    // SAFETY: the trait contract.
    unsafe {
        let half = [
            T::add(sums[0], sums[4]),
            T::add(sums[1], sums[5]),
            T::add(sums[2], sums[6]),
            T::add(sums[3], sums[7]),
        ];
        let quarter = [T::add(half[0], half[2]), T::add(half[1], half[3])];
        T::fold(T::add(quarter[0], quarter[1]))
    }
}
