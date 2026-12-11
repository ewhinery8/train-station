//! Scaled query packs and the value gather: the only operand copies the forward makes.
//!
//! A group's queries are packed once with the scale applied, `fl(Q · s)`, in the layout its
//! score product reads: rows for a query-major tile, transposed for a key-major one, padded
//! to whole vectors of rows so the product never takes a partial output vector. Keys are
//! never copied. Values are gathered only when a key's values are not adjacent.

use crate::ops::scaled_dot_product_attention::shape::Matrix;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;
use crate::ops::shared::simd::Isa;

/// A block of rows of a live matrix, starting at `first_row`.
#[derive(Clone, Copy)]
pub(in crate::ops::scaled_dot_product_attention) struct Rows {
    pub(in crate::ops::scaled_dot_product_attention) matrix: Matrix,
    pub(in crate::ops::scaled_dot_product_attention) first_row: usize,
    pub(in crate::ops::scaled_dot_product_attention) rows: usize,
    pub(in crate::ops::scaled_dot_product_attention) columns: usize,
}

impl Rows {
    /// # Safety
    /// `(row, column)` is inside the block.
    #[inline(always)]
    pub(in crate::ops::scaled_dot_product_attention) unsafe fn element(
        &self,
        row: usize,
        column: usize,
    ) -> *const f32 {
        let matrix = self.matrix;
        let offset = (self.first_row + row) as isize * matrix.row + column as isize * matrix.column;
        // SAFETY: the caller named an element of the realized matrix.
        unsafe { matrix.pointer.add(matrix.base).byte_offset(offset).cast() }
    }
}

/// Transposes eight vectors of eight lanes in place: lane `j` of vector `i` becomes lane `i`
/// of vector `j`.
///
/// # Safety
/// AVX is enabled in the caller.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(in crate::ops::scaled_dot_product_attention) unsafe fn transpose8(
    lines: &mut [arch::__m256; 8],
) {
    // SAFETY: register shuffles under the caller's AVX.
    unsafe {
        let mut pairs = [arch::_mm256_setzero_ps(); 8];
        for index in 0..4 {
            pairs[2 * index] = arch::_mm256_unpacklo_ps(lines[2 * index], lines[2 * index + 1]);
            pairs[2 * index + 1] = arch::_mm256_unpackhi_ps(lines[2 * index], lines[2 * index + 1]);
        }

        let mut quads = [arch::_mm256_setzero_ps(); 8];
        for half in 0..2 {
            let (low, high) = (pairs[4 * half], pairs[4 * half + 2]);
            quads[4 * half] = arch::_mm256_shuffle_ps::<0x44>(low, high);
            quads[4 * half + 1] = arch::_mm256_shuffle_ps::<0xee>(low, high);

            let (low, high) = (pairs[4 * half + 1], pairs[4 * half + 3]);
            quads[4 * half + 2] = arch::_mm256_shuffle_ps::<0x44>(low, high);
            quads[4 * half + 3] = arch::_mm256_shuffle_ps::<0xee>(low, high);
        }

        for index in 0..4 {
            lines[index] = arch::_mm256_permute2f128_ps::<0x20>(quads[index], quads[index + 4]);
            lines[index + 4] = arch::_mm256_permute2f128_ps::<0x31>(quads[index], quads[index + 4]);
        }
    }
}

/// Packs `fl(source · scale)` row-major: `out[row · columns + column]`.
///
/// # Safety
/// The host supports `isa`. The block is initialized and `out` holds `rows × columns`
/// exclusive elements.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn scaled_rows(
    isa: Option<Isa>,
    source: &Rows,
    pack: (f32, *mut f32),
) {
    let (scale, out) = pack;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let adjacent = source.matrix.column == size_of::<f32>() as isize;

    for row in 0..source.rows {
        // SAFETY: the row is inside the block and the pack.
        unsafe {
            let line = out.add(row * source.columns);
            let done = match isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(Isa::Avx2 | Isa::Avx512) if adjacent => {
                    scaled_line_avx2(source.element(row, 0), source.columns, (scale, line))
                }
                _ => 0,
            };

            for column in done..source.columns {
                line.add(column)
                    .write(source.element(row, column).read() * scale);
            }
        }
    }
}

/// The whole vectors of one adjacent row times `scale`; returns the elements written.
///
/// # Safety
/// AVX2 is present. `source` holds `count` initialized elements and `pack.1` as many exclusive
/// ones.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scaled_line_avx2(source: *const f32, count: usize, pack: (f32, *mut f32)) -> usize {
    let (scale, out) = pack;
    let whole = count / 8 * 8;

    // SAFETY: each vector is inside the row and the pack.
    unsafe {
        let factor = arch::_mm256_set1_ps(scale);
        for column in (0..whole).step_by(8) {
            let lanes = arch::_mm256_mul_ps(arch::_mm256_loadu_ps(source.add(column)), factor);
            arch::_mm256_storeu_ps(out.add(column), lanes);
        }
    }

    whole
}

/// Where a transposed pack goes: the scale, the pack, and its lanes per column. Lanes past
/// the source's rows are written as `+0.0`.
pub(in crate::ops::scaled_dot_product_attention) type Transposed = (f32, *mut f32, usize);

/// Packs `fl(source · scale)` transposed: `out[column · lanes + row]`.
///
/// # Safety
/// The host supports `isa`. The block is initialized, `lanes >= rows` (a multiple of eight on
/// a vector ISA) and `out` holds `columns × lanes` exclusive elements.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn scaled_transposed(
    isa: Option<Isa>,
    source: &Rows,
    pack: Transposed,
) {
    let (scale, out, lanes) = pack;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let adjacent = source.matrix.column == size_of::<f32>() as isize;

    let whole_columns = match isa {
        // SAFETY: the caller proved the block and the pack; AVX2 is present on this path.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx2 | Isa::Avx512) if adjacent => unsafe {
            scaled_transposed_avx2(source, pack)
        },
        _ => 0,
    };

    for column in whole_columns..source.columns {
        // SAFETY: the column's lanes are inside the pack and its rows inside the block.
        unsafe {
            let line = out.add(column * lanes);
            for row in 0..source.rows {
                line.add(row)
                    .write(source.element(row, column).read() * scale);
            }
            for row in source.rows..lanes {
                line.add(row).write(0.0);
            }
        }
    }
}

/// The whole eight-column blocks of an adjacent-column source, every row and padding lane of
/// them; returns the columns covered.
///
/// # Safety
/// AVX2 is present; as for [`scaled_transposed`] with adjacent columns and `lanes` a multiple
/// of eight.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scaled_transposed_avx2(source: &Rows, pack: Transposed) -> usize {
    let (scale, out, lanes) = pack;
    let whole_columns = source.columns / 8 * 8;

    // SAFETY: every block's live rows are inside the source, and its eight lanes inside the
    // pack's padded columns.
    unsafe {
        let factor = arch::_mm256_set1_ps(scale);

        for row in (0..source.rows).step_by(8) {
            let live = (source.rows - row).min(8);

            for column in (0..whole_columns).step_by(8) {
                let mut lines = [arch::_mm256_setzero_ps(); 8];
                for (index, line) in lines.iter_mut().enumerate().take(live) {
                    let loaded = arch::_mm256_loadu_ps(source.element(row + index, column));
                    *line = arch::_mm256_mul_ps(loaded, factor);
                }

                transpose8(&mut lines);

                for (index, &line) in lines.iter().enumerate() {
                    arch::_mm256_storeu_ps(out.add((column + index) * lanes + row), line);
                }
            }
        }

        for column in 0..whole_columns {
            for row in (source.rows.next_multiple_of(8)..lanes).step_by(8) {
                arch::_mm256_storeu_ps(out.add(column * lanes + row), arch::_mm256_setzero_ps());
            }
        }
    }

    whole_columns
}

/// Copies a block row-major: `out[row · columns + column]`.
///
/// # Safety
/// The block is initialized and `out` holds `rows × columns` exclusive elements.
pub(in crate::ops::scaled_dot_product_attention) unsafe fn gathered_rows(
    source: &Rows,
    out: *mut f32,
) {
    for row in 0..source.rows {
        for column in 0..source.columns {
            // SAFETY: the element is inside the block and the copy.
            unsafe {
                out.add(row * source.columns + column)
                    .write(source.element(row, column).read());
            }
        }
    }
}
