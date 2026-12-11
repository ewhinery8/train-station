//! Masks, applied in place to one leaf of scores.
//!
//! A pair is excluded where a Boolean mask is clear, where a float mask element is exactly
//! `-inf`, and under the causal rule where the key is beyond the query. An excluded pair's
//! score is set to `-inf` whatever it held, so nothing of its key reaches the row's maximum
//! or sum. A float mask adds every other element to its score under IEEE rules; a set
//! Boolean element leaves its score as it is. Adjacent mask rows take vectors in both tile
//! layouts; broadcast and strided masks take the scalar walk.

use super::MaskKind;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::pack::transpose8;
use super::shape::Matrix;
use super::softmax::Tile;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;
use crate::ops::shared::simd::Isa;

/// One batch matrix of an explicit mask: rows by query, elements by key. A broadcast axis has
/// a zero stride.
#[derive(Clone, Copy)]
pub(super) struct MaskRows {
    pub(super) matrix: Matrix,
    pub(super) kind: MaskKind,
}

impl MaskRows {
    /// # Safety
    /// `(query, key)` is inside the mask's broadcast extent.
    #[inline(always)]
    unsafe fn element(&self, query: usize, key: usize) -> *const u8 {
        let matrix = self.matrix;
        let offset = query as isize * matrix.row + key as isize * matrix.column;
        // SAFETY: the caller named a logical mask element.
        unsafe { matrix.pointer.add(matrix.base).byte_offset(offset) }
    }

    /// The score of one pair under the mask: `-inf` where the pair is excluded, the score
    /// plus a float element elsewhere, and the score itself under a set Boolean element.
    ///
    /// # Safety
    /// As for [`MaskRows::element`].
    #[inline(always)]
    pub(super) unsafe fn masked(&self, pair: (usize, usize), score: f32) -> f32 {
        // SAFETY: the caller named a logical mask element of this kind.
        unsafe {
            let element = self.element(pair.0, pair.1);
            match self.kind {
                MaskKind::Bool if element.read() != 0 => score,
                MaskKind::Bool => f32::NEG_INFINITY,
                MaskKind::Float => {
                    let bias = element.cast::<f32>().read_unaligned();
                    if bias == f32::NEG_INFINITY {
                        f32::NEG_INFINITY
                    } else {
                        score + bias
                    }
                }
                MaskKind::None => unreachable!("a mask operand has a kind"),
            }
        }
    }

    /// Whether the mask excludes one pair.
    ///
    /// # Safety
    /// As for [`MaskRows::element`].
    #[inline(always)]
    pub(super) unsafe fn excludes(&self, query: usize, key: usize) -> bool {
        // SAFETY: the caller named a logical mask element of this kind.
        unsafe {
            let element = self.element(query, key);
            match self.kind {
                MaskKind::Bool => element.read() == 0,
                MaskKind::Float => element.cast::<f32>().read_unaligned() == f32::NEG_INFINITY,
                MaskKind::None => unreachable!("a mask operand has a kind"),
            }
        }
    }

    /// Whether a row's keys are adjacent elements.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    fn adjacent(&self) -> bool {
        let width = if self.kind == MaskKind::Bool { 1 } else { 4 };
        self.matrix.column == width
    }
}

/// Where a tile sits in its matrix: its first query row and first key.
pub(super) type Origin = (usize, usize);

/// Applies the mask to every score of the tile.
///
/// # Safety
/// The host supports `isa`. The tile holds `rows × count` initialized exclusive scores and the
/// mask covers the tile's queries and keys.
pub(super) unsafe fn apply_mask(isa: Option<Isa>, mask: &MaskRows, placed: (&Tile, Origin)) {
    let (tile, (first_row, first_key)) = placed;
    let (done_rows, done_keys) = match isa {
        // SAFETY: the caller proved the tile and the mask; AVX2 is present on this path.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx2 | Isa::Avx512) if mask.adjacent() => unsafe {
            if tile.query_major() {
                along_avx2(mask, placed)
            } else {
                crossed_avx2(mask, placed)
            }
        },
        _ => (0, 0),
    };

    for row in 0..tile.rows {
        let first = if row < done_rows { done_keys } else { 0 };
        for key in first..tile.count {
            // SAFETY: the element is inside the tile and the mask.
            unsafe {
                let score = tile.element(row, key);
                score.write(mask.masked((first_row + row, first_key + key), score.read()));
            }
        }
    }
}

/// Eight adjacent mask elements as biases: a float mask's elements, and for a Boolean mask
/// `-inf` where it is clear and `+0.0` where it is set.
///
/// # Safety
/// AVX2 is enabled in the caller; `source` holds eight elements of `kind`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn biases(source: *const u8, kind: MaskKind) -> arch::__m256 {
    // SAFETY: the caller proved eight elements.
    unsafe {
        if kind == MaskKind::Float {
            return arch::_mm256_loadu_ps(source.cast());
        }

        let set = arch::_mm256_cvtepu8_epi32(arch::_mm_loadl_epi64(source.cast()));
        let clear = arch::_mm256_cmpeq_epi32(set, arch::_mm256_setzero_si256());
        arch::_mm256_and_ps(
            arch::_mm256_castsi256_ps(clear),
            arch::_mm256_set1_ps(f32::NEG_INFINITY),
        )
    }
}

/// Eight scores under their biases: `-inf` where the bias is `-inf`, the sum with a float
/// bias elsewhere, and the score itself beside a set Boolean element.
///
/// # Safety
/// AVX2 is enabled in the caller.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn merged(scores: arch::__m256, biases: arch::__m256, kind: MaskKind) -> arch::__m256 {
    // SAFETY: register arithmetic under the caller's AVX2.
    unsafe {
        let closed = arch::_mm256_set1_ps(f32::NEG_INFINITY);
        let excluded = arch::_mm256_cmp_ps::<{ arch::_CMP_EQ_OQ }>(biases, closed);
        let open = if kind == MaskKind::Float {
            arch::_mm256_add_ps(scores, biases)
        } else {
            scores
        };

        arch::_mm256_blendv_ps(open, closed, excluded)
    }
}

/// A query-major tile against adjacent mask rows; returns the rows and keys covered.
///
/// # Safety
/// AVX2 is present; as for `add_mask` with adjacent keys in both.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn along_avx2(mask: &MaskRows, placed: (&Tile, Origin)) -> (usize, usize) {
    let (tile, (first_row, first_key)) = placed;
    let whole = tile.count / 8 * 8;

    for row in 0..tile.rows {
        for key in (0..whole).step_by(8) {
            // SAFETY: the eight keys are inside the tile row and the mask row.
            unsafe {
                let score = tile.element(row, key);
                let bias = biases(mask.element(first_row + row, first_key + key), mask.kind);
                arch::_mm256_storeu_ps(
                    score,
                    merged(arch::_mm256_loadu_ps(score), bias, mask.kind),
                );
            }
        }
    }

    (tile.rows, whole)
}

/// A key-major tile of padded lanes against adjacent mask rows, eight rows by eight keys at a
/// time; returns the rows and keys covered. Padding lanes keep their scores.
///
/// # Safety
/// AVX2 is present; as for `add_mask` with a multiple of eight adjacent lanes per key in
/// the tile and adjacent keys in the mask.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn crossed_avx2(mask: &MaskRows, placed: (&Tile, Origin)) -> (usize, usize) {
    let (tile, (first_row, first_key)) = placed;
    let whole_keys = tile.count / 8 * 8;

    for row in (0..tile.rows).step_by(8) {
        let live = (tile.rows - row).min(8);

        for key in (0..whole_keys).step_by(8) {
            // SAFETY: the block's live rows are inside the mask, and its eight lanes of
            // eight keys inside the tile.
            unsafe {
                let mut lines = [arch::_mm256_setzero_ps(); 8];
                for (index, line) in lines.iter_mut().enumerate().take(live) {
                    let source = mask.element(first_row + row + index, first_key + key);
                    *line = biases(source, mask.kind);
                }

                transpose8(&mut lines);

                for (index, &line) in lines.iter().enumerate() {
                    let score = tile.element(row, key + index);
                    arch::_mm256_storeu_ps(
                        score,
                        merged(arch::_mm256_loadu_ps(score), line, mask.kind),
                    );
                }
            }
        }
    }

    (tile.rows, whole_keys)
}

/// Sets every score whose key is beyond its query to `-inf`.
///
/// # Safety
/// The tile holds `rows × count` initialized exclusive scores.
pub(super) unsafe fn apply_causal(placed: (&Tile, Origin)) {
    let (tile, (first_row, first_key)) = placed;

    // Keys at or below the group's first query are open to all of its rows.
    for key in (first_row + 1).saturating_sub(first_key)..tile.count {
        let masked = (first_key + key - first_row).min(tile.rows);
        for row in 0..masked {
            // SAFETY: the element is inside the tile.
            unsafe { tile.element(row, key).write(f32::NEG_INFINITY) };
        }
    }
}
