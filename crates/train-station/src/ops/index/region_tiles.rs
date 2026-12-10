//! Strided copies for an injective index region.
//!
//! Integer loads and stores keep signed-zero and NaN payloads. A 4×4 register
//! transpose applies when region rows are contiguous in the source and region
//! columns are contiguous in the destination. AVX-512 is not selected here.

use crate::ops::shared::simd::CpuFeatures;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct RegionCopy {
    pub width: usize,
    pub lane: RegionLane,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum RegionLane {
    Scalar,
    Sse,
    Avx2,
}

impl RegionLane {
    #[inline]
    pub(super) fn from_features(features: CpuFeatures) -> Self {
        if features.avx2() {
            Self::Avx2
        } else if features.sse2() {
            Self::Sse
        } else {
            Self::Scalar
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static EXECUTED_LANES: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_executed_lanes() -> u8 {
    EXECUTED_LANES.with(|lanes| lanes.replace(0))
}

#[cfg(all(test, target_arch = "x86_64"))]
fn note_lane(lane: RegionLane) {
    EXECUTED_LANES.with(|lanes| lanes.set(lanes.get() | (1 << lane as u8)));
}

/// One 1D run that is not a unit-stride memcpy on both sides.
pub(super) struct StridedCopy {
    pub destination: *mut u8,
    pub source: *const u8,
    pub length: usize,
    pub destination_step: isize,
    pub source_step: isize,
}

/// Last two walked axes, in region order (rows, then columns).
#[derive(Clone, Copy)]
pub(super) struct RegionGrid {
    pub parent: isize,
    pub other: isize,
    pub rows: usize,
    pub columns: usize,
    pub row_parent: isize,
    pub row_other: isize,
    pub column_parent: isize,
    pub column_other: isize,
}

/// # Safety
///
/// `copy` addresses `length` elements of `WIDTH` bytes on both sides. The
/// allocations do not overlap. `lane` is scalar, or SSE2/AVX2 is enabled.
pub(super) unsafe fn copy_strided<const WIDTH: usize>(copy: &StridedCopy, lane: RegionLane) {
    let unit_source = copy.source_step == WIDTH as isize;
    let unit_destination = copy.destination_step == WIDTH as isize;
    let broadcast = copy.source_step == 0 && unit_destination;
    let vector = lane != RegionLane::Scalar && (unit_source || unit_destination || broadcast);

    if vector && matches!(WIDTH, 4 | 8) {
        let chunk = if lane == RegionLane::Avx2 {
            32 / WIDTH
        } else {
            16 / WIDTH
        };
        if copy.length >= chunk {
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: forwarded span; the owning runtime permits `lane`.
                unsafe { copy_vector::<WIDTH>(copy, lane == RegionLane::Avx2) };
                return;
            }
        }
    }

    // SAFETY: forwarded span.
    unsafe { copy_elements::<WIDTH>(copy, 0) };
}

/// # Safety
/// As [`copy_strided`], for every element of `grid`. `lane` is SSE2 or AVX2.
pub(super) unsafe fn copy_grid<const WIDTH: usize>(
    grid: &RegionGrid,
    bases: (*mut u8, *const u8),
    lane: RegionLane,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: forwarded grid; the wrapper enables the selected ISA.
        unsafe {
            if lane == RegionLane::Avx2 {
                copy_grid_avx2::<WIDTH>(grid, bases);
            } else {
                copy_grid_sse::<WIDTH>(grid, bases);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = lane;
        // SAFETY: forwarded grid.
        unsafe { copy_grid_scalar::<WIDTH>(grid, bases) };
    }
}

/// # Safety
/// Elements `[start, length)` of `WIDTH` bytes are in range.
unsafe fn copy_elements<const WIDTH: usize>(copy: &StridedCopy, start: usize) {
    for index in start..copy.length {
        // SAFETY: forwarded element.
        unsafe {
            let destination = copy
                .destination
                .wrapping_offset((index as isize).wrapping_mul(copy.destination_step));
            let source = if copy.source_step == 0 {
                copy.source
            } else {
                copy.source
                    .wrapping_offset((index as isize).wrapping_mul(copy.source_step))
            };

            destination.copy_from_nonoverlapping(source, WIDTH);
        }
    }
}

/// # Safety
/// As [`copy_grid`] on any target.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn copy_grid_scalar<const WIDTH: usize>(grid: &RegionGrid, bases: (*mut u8, *const u8)) {
    for row in 0..grid.rows {
        for column in 0..grid.columns {
            // SAFETY: forwarded element.
            unsafe { copy_at::<WIDTH>(grid, bases, (row, column)) };
        }
    }
}

/// # Safety
/// Row and column lie inside `grid`.
#[inline(always)]
unsafe fn copy_at<const WIDTH: usize>(
    grid: &RegionGrid,
    bases: (*mut u8, *const u8),
    at: (usize, usize),
) {
    let (row, column) = at;
    let (to, from) = bases;

    let destination = to.wrapping_offset(
        grid.parent + row as isize * grid.row_parent + column as isize * grid.column_parent,
    );
    let source = from.wrapping_offset(
        grid.other + row as isize * grid.row_other + column as isize * grid.column_other,
    );

    // SAFETY: forwarded element.
    unsafe { destination.copy_from_nonoverlapping(source, WIDTH) };
}

/// # Safety
/// As [`copy_grid`], with SSE2 or AVX2 available so the register transpose can inline.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_grid_tiles<const WIDTH: usize>(grid: &RegionGrid, bases: (*mut u8, *const u8)) {
    let rows_main = grid.rows / 4 * 4;
    let columns_main = grid.columns / 4 * 4;
    let (to, from) = bases;
    let row_step = grid.row_parent as usize;

    for row in (0..rows_main).step_by(4) {
        for column in (0..columns_main).step_by(4) {
            let source = from.wrapping_offset(
                grid.other + row as isize * grid.row_other + column as isize * grid.column_other,
            );
            let destination = to.wrapping_offset(
                grid.parent + row as isize * grid.row_parent + column as isize * grid.column_parent,
            );

            // SAFETY: four in-range rows and columns. Source rows are adjacent
            // `WIDTH`-byte elements; destination columns are adjacent.
            unsafe {
                transpose_word::<WIDTH>((source, destination), (grid.column_other, row_step))
            };
        }
    }

    for row in 0..grid.rows {
        for column in columns_main..grid.columns {
            // SAFETY: the column edge is inside the grid and outside the tiled rectangle.
            unsafe { copy_at::<WIDTH>(grid, bases, (row, column)) };
        }
    }

    for row in rows_main..grid.rows {
        for column in 0..columns_main {
            // SAFETY: the row edge stops before the column edge, so the corner is written once.
            unsafe { copy_at::<WIDTH>(grid, bases, (row, column)) };
        }
    }
}

/// # Safety
/// As [`crate::ops::copy::transpose_tile`] for an element of `WIDTH` bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_word<const WIDTH: usize>(
    pointers: (*const u8, *mut u8),
    steps: (isize, usize),
) {
    // SAFETY: forwarded tile.
    unsafe {
        match WIDTH {
            1 => crate::ops::copy::transpose_tile::<u8>(pointers, steps),
            2 => crate::ops::copy::transpose_tile::<u16>(pointers, steps),
            4 => crate::ops::copy::transpose_tile::<u32>(pointers, steps),
            8 => crate::ops::copy::transpose_tile::<u64>(pointers, steps),
            16 => crate::ops::copy::transpose_tile::<u128>(pointers, steps),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// # Safety
/// As [`copy_grid`], with AVX2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_grid_avx2<const WIDTH: usize>(grid: &RegionGrid, bases: (*mut u8, *const u8)) {
    #[cfg(test)]
    note_lane(RegionLane::Avx2);
    // SAFETY: AVX2 includes the SSE2 transpose. The tile body inlines here.
    unsafe { copy_grid_tiles::<WIDTH>(grid, bases) };
}

/// # Safety
/// As [`copy_grid`], with SSE2 available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn copy_grid_sse<const WIDTH: usize>(grid: &RegionGrid, bases: (*mut u8, *const u8)) {
    #[cfg(test)]
    note_lane(RegionLane::Sse);
    // SAFETY: SSE2 is available. The tile body inlines here.
    unsafe { copy_grid_tiles::<WIDTH>(grid, bases) };
}

/// # Safety
/// As [`copy_strided`] for `WIDTH` of 4 or 8, with the selected ISA available.
#[cfg(target_arch = "x86_64")]
unsafe fn copy_vector<const WIDTH: usize>(copy: &StridedCopy, avx2: bool) {
    // SAFETY: forwarded; `avx2` selects a feature the owning runtime permits.
    unsafe {
        if WIDTH == 4 {
            if avx2 {
                avx2_run::<4, 8>(copy);
            } else {
                sse_run::<4, 4>(copy);
            }
        } else if avx2 {
            avx2_run::<8, 4>(copy);
        } else {
            sse_run::<8, 2>(copy);
        }
    }
}

/// # Safety
/// As [`copy_vector`], with AVX2 available. `CHUNK * WIDTH` is 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_run<const WIDTH: usize, const CHUNK: usize>(copy: &StridedCopy) {
    #[cfg(test)]
    note_lane(RegionLane::Avx2);
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_storeu_si256,
    };

    let mut index = 0;
    while index + CHUNK <= copy.length {
        // SAFETY: the chunk is inside the forwarded run. Loads and stores are unaligned.
        unsafe {
            let destination = copy.destination.add(index * WIDTH);

            if copy.source_step == 0 {
                if WIDTH == 4 {
                    let bits = copy.source.cast::<i32>().read_unaligned();
                    _mm256_storeu_si256(destination.cast(), _mm256_set1_epi32(bits));
                } else {
                    let bits = copy.source.cast::<i64>().read_unaligned();
                    _mm256_storeu_si256(destination.cast(), _mm256_set1_epi64x(bits));
                }
            } else if copy.source_step == WIDTH as isize {
                let mut bytes = [0u8; 32];
                let loaded = _mm256_loadu_si256(copy.source.add(index * WIDTH).cast());
                _mm256_storeu_si256(bytes.as_mut_ptr().cast(), loaded);
                scatter_chunk::<WIDTH, CHUNK>(copy, index, bytes.as_ptr());
            } else {
                let mut bytes = [0u8; 32];
                gather_chunk::<WIDTH, CHUNK>(copy, index, &mut bytes);
                let loaded = _mm256_loadu_si256(bytes.as_ptr().cast());
                _mm256_storeu_si256(destination.cast(), loaded);
            }
        }

        index += CHUNK;
    }

    // SAFETY: the tail is the remainder of the forwarded run.
    unsafe { copy_elements::<WIDTH>(copy, index) };
}

/// # Safety
/// As [`copy_vector`], with SSE2 available. `CHUNK * WIDTH` is 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn sse_run<const WIDTH: usize, const CHUNK: usize>(copy: &StridedCopy) {
    #[cfg(test)]
    note_lane(RegionLane::Sse);
    use std::arch::x86_64::{_mm_loadu_si128, _mm_set1_epi32, _mm_set1_epi64x, _mm_storeu_si128};

    let mut index = 0;
    while index + CHUNK <= copy.length {
        // SAFETY: the chunk is inside the forwarded run. Loads and stores are unaligned.
        unsafe {
            let destination = copy.destination.add(index * WIDTH);

            if copy.source_step == 0 {
                if WIDTH == 4 {
                    let bits = copy.source.cast::<i32>().read_unaligned();
                    _mm_storeu_si128(destination.cast(), _mm_set1_epi32(bits));
                } else {
                    let bits = copy.source.cast::<i64>().read_unaligned();
                    _mm_storeu_si128(destination.cast(), _mm_set1_epi64x(bits));
                }
            } else if copy.source_step == WIDTH as isize {
                let mut bytes = [0u8; 16];
                let loaded = _mm_loadu_si128(copy.source.add(index * WIDTH).cast());
                _mm_storeu_si128(bytes.as_mut_ptr().cast(), loaded);
                scatter_chunk::<WIDTH, CHUNK>(copy, index, bytes.as_ptr());
            } else {
                let mut bytes = [0u8; 32];
                gather_chunk::<WIDTH, CHUNK>(copy, index, &mut bytes);
                let loaded = _mm_loadu_si128(bytes.as_ptr().cast());
                _mm_storeu_si128(destination.cast(), loaded);
            }
        }

        index += CHUNK;
    }

    // SAFETY: the tail is the remainder of the forwarded run.
    unsafe { copy_elements::<WIDTH>(copy, index) };
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn scatter_chunk<const WIDTH: usize, const CHUNK: usize>(
    copy: &StridedCopy,
    index: usize,
    bytes: *const u8,
) {
    for lane in 0..CHUNK {
        let destination = copy
            .destination
            .wrapping_offset(((index + lane) as isize).wrapping_mul(copy.destination_step));

        // SAFETY: lane `lane` was loaded from an in-range source element.
        unsafe {
            destination.copy_from_nonoverlapping(bytes.add(lane * WIDTH), WIDTH);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn gather_chunk<const WIDTH: usize, const CHUNK: usize>(
    copy: &StridedCopy,
    index: usize,
    bytes: &mut [u8; 32],
) {
    for lane in 0..CHUNK {
        let source = copy
            .source
            .wrapping_offset(((index + lane) as isize).wrapping_mul(copy.source_step));

        // SAFETY: lane `lane` is an in-range source element.
        unsafe {
            bytes
                .as_mut_ptr()
                .add(lane * WIDTH)
                .copy_from_nonoverlapping(source, WIDTH);
        }
    }
}
