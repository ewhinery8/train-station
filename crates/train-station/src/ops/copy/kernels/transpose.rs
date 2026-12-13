//! Four-by-four register transposes. Every load and store admits byte alignment.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128, _mm_srli_si128,
    _mm_storel_epi64, _mm_storeu_si128, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi8,
    _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

/// # Safety
/// Four source columns each contain four adjacent `T` elements; column
/// starts are `steps.0` bytes apart. Four exclusive output rows are `steps.1`
/// bytes apart. Allocations do not overlap. SSE2 is available and the function
/// is inlined into the enclosing SSE2/AVX2 tile loop.
#[inline(always)]
pub(in crate::ops) unsafe fn transpose_tile<T>(
    pointers: (*const u8, *mut u8),
    steps: (isize, usize),
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the enclosing tile loop establishes SSE2 or AVX2 availability.
    unsafe {
        match size_of::<T>() {
            1 => transpose_body::<1>(pointers, steps),
            2 => transpose_body::<2>(pointers, steps),
            4 => transpose_body::<4>(pointers, steps),
            8 => transpose_body::<8>(pointers, steps),
            16 => transpose_body::<16>(pointers, steps),
            _ => unreachable!("copy element width"),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (size_of::<T>(), pointers, steps);
        unreachable!("x86 register transpose is not eligible on this target");
    }
}

/// # Safety
/// As [`transpose_tile`], with SSE2 available.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_body<const WIDTH: usize>(
    pointers: (*const u8, *mut u8),
    steps: (isize, usize),
) {
    let (source, output) = pointers;
    let (column_step, row_step) = steps;

    // SAFETY: all accesses are inside the four-by-four tile. Narrow loads do
    // not read the padding beyond a column; wide elements are opaque bits.
    unsafe {
        if WIDTH <= 4 {
            let columns = std::array::from_fn::<_, 4, _>(|column| {
                let pointer = source.offset(column as isize * column_step);
                match WIDTH {
                    1 => _mm_cvtsi32_si128(pointer.cast::<i32>().read_unaligned()),
                    2 => _mm_loadl_epi64(pointer.cast()),
                    _ => _mm_loadu_si128(pointer.cast()),
                }
            });
            let [first, second, third, fourth] = columns;

            if WIDTH == 1 {
                let pairs = _mm_unpacklo_epi8(first, second);
                let other = _mm_unpacklo_epi8(third, fourth);
                let rows = _mm_unpacklo_epi16(pairs, other);
                for (row, values) in [
                    rows,
                    _mm_srli_si128::<4>(rows),
                    _mm_srli_si128::<8>(rows),
                    _mm_srli_si128::<12>(rows),
                ]
                .into_iter()
                .enumerate()
                {
                    output
                        .add(row * row_step)
                        .cast::<i32>()
                        .write_unaligned(_mm_cvtsi128_si32(values));
                }
            } else if WIDTH == 2 {
                let pairs = _mm_unpacklo_epi16(first, second);
                let other = _mm_unpacklo_epi16(third, fourth);
                let low = _mm_unpacklo_epi32(pairs, other);
                let high = _mm_unpackhi_epi32(pairs, other);
                for (row, values) in [
                    low,
                    _mm_srli_si128::<8>(low),
                    high,
                    _mm_srli_si128::<8>(high),
                ]
                .into_iter()
                .enumerate()
                {
                    _mm_storel_epi64(output.add(row * row_step).cast(), values);
                }
            } else {
                let low = _mm_unpacklo_epi32(first, second);
                let high = _mm_unpackhi_epi32(first, second);
                let other_low = _mm_unpacklo_epi32(third, fourth);
                let other_high = _mm_unpackhi_epi32(third, fourth);
                let rows = [
                    _mm_unpacklo_epi64(low, other_low),
                    _mm_unpackhi_epi64(low, other_low),
                    _mm_unpacklo_epi64(high, other_high),
                    _mm_unpackhi_epi64(high, other_high),
                ];
                for (row, values) in rows.into_iter().enumerate() {
                    _mm_storeu_si128(output.add(row * row_step).cast(), values);
                }
            }
        } else {
            transpose_wide::<WIDTH>(pointers, steps);
        }
    }
}

/// # Safety
/// As [`transpose_body`], for eight- or sixteen-byte elements.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_wide<const WIDTH: usize>(
    pointers: (*const u8, *mut u8),
    steps: (isize, usize),
) {
    let (source, output) = pointers;
    let (column_step, row_step) = steps;

    // SAFETY: each sub-tile is inside the proven four-by-four tile.
    unsafe {
        if WIDTH == 8 {
            for row in (0..4).step_by(2) {
                for column in (0..4).step_by(2) {
                    let first = _mm_loadu_si128(
                        source
                            .offset(row as isize * 8 + column as isize * column_step)
                            .cast(),
                    );
                    let second = _mm_loadu_si128(
                        source
                            .offset(row as isize * 8 + (column + 1) as isize * column_step)
                            .cast(),
                    );
                    _mm_storeu_si128(
                        output.add(row * row_step + column * 8).cast(),
                        _mm_unpacklo_epi64(first, second),
                    );
                    _mm_storeu_si128(
                        output.add((row + 1) * row_step + column * 8).cast(),
                        _mm_unpackhi_epi64(first, second),
                    );
                }
            }
        } else {
            for column in 0..4 {
                let pointer = source.offset(column as isize * column_step);
                let rows = std::array::from_fn::<_, 4, _>(|row| {
                    _mm_loadu_si128(pointer.add(row * 16).cast())
                });
                for (row, values) in rows.into_iter().enumerate() {
                    _mm_storeu_si128(output.add(row * row_step + column * 16).cast(), values);
                }
            }
        }
    }
}
