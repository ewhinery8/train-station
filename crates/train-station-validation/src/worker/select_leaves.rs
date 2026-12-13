//! Frozen leaves for the timed selection and scatter operations (`gather`,
//! `index_select`, `masked_select`, `masked_fill`, `scatter`, `scatter_add`,
//! `masked_scatter`), shared by the candidate and LibTorch timing workers so both
//! time the same index and mask bytes.

use super::TimingPattern;

/// Element type of one timed operand.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Leaf {
    F32,
    Bool,
    I64,
}

impl Leaf {
    /// Bytes per element (the native descriptors need it).
    #[cfg(feature = "libtorch-reference")]
    #[inline]
    pub(crate) const fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bool => 1,
            Self::I64 => 8,
        }
    }
}

impl TimingPattern {
    /// True for the selection leaf patterns.
    #[inline]
    pub(crate) const fn is_select(self) -> bool {
        self as u8 >= Self::SelectIndex as u8 && self as u8 <= Self::SelectMask50Transposed as u8
    }

    /// True when the source (operand 0) is the transpose of a square matrix.
    #[inline]
    pub(crate) const fn source_transposed(self) -> bool {
        matches!(
            self,
            Self::SelectIndexTransposed | Self::SelectMask50Transposed
        )
    }

    /// Percent of mask positions that are true; zero for the index patterns.
    #[inline]
    pub(crate) const fn mask_percent(self) -> u64 {
        match self {
            Self::SelectMask10 => 10,
            Self::SelectMask50 | Self::SelectMask50Transposed => 50,
            Self::SelectMask90 => 90,
            _ => 0,
        }
    }

    /// Operand element types for a selection or scatter operation, or `None` when
    /// the pattern is not a selection pattern or the operation does not use it.
    /// The third operand of a scatter is its source, always F32 ones.
    #[inline]
    pub(crate) fn select_leaves(self, operation: &str) -> Option<&'static [Leaf]> {
        if !self.is_select() {
            return None;
        }
        match (operation, self.mask_percent() != 0) {
            ("gather" | "index_select", false) => Some(&[Leaf::F32, Leaf::I64]),
            ("masked_select" | "masked_fill", true) => Some(&[Leaf::F32, Leaf::Bool]),
            ("scatter" | "scatter_add", false) => Some(&[Leaf::F32, Leaf::I64, Leaf::F32]),
            ("masked_scatter", true) => Some(&[Leaf::F32, Leaf::Bool, Leaf::F32]),
            _ => None,
        }
    }
}

/// `(rank, dims)` of one timed operand.
pub(crate) type OperandShape = (u8, [u32; 3]);

/// The shapes of every operand of a timed selection or scatter row, given the
/// target or source `first` and the index or mask `second`. A scatter's source has
/// the index's shape; a masked scatter's source has the target's.
pub(crate) fn operand_shapes(
    operation: &str,
    first: OperandShape,
    second: OperandShape,
) -> Vec<OperandShape> {
    match operation {
        "scatter" | "scatter_add" => vec![first, second, second],
        "masked_scatter" => vec![first, second, first],
        _ if second.0 > 0 => vec![first, second],
        _ => vec![first],
    }
}

/// Extent of the axis a `gather` / `index_select` indexes: the dim attribute is
/// a little-endian i64 that may be negative.
pub(crate) fn indexed_extent(attributes: &[u8], rank: u8, dims: [u32; 3]) -> Option<u64> {
    let rank = usize::from(rank.max(1)).min(3);
    let dim = i64::from_le_bytes(attributes.get(..8)?.try_into().ok()?);
    let rank_signed = i64::try_from(rank).ok()?;
    let wrapped = if dim < 0 { dim + rank_signed } else { dim };
    let axis = usize::try_from(wrapped).ok().filter(|axis| *axis < rank)?;
    Some(u64::from(dims[axis]))
}

#[inline]
const fn mix(position: u64) -> u64 {
    let mut x = position.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The i64 index at `position`: uniform over `0..extent`, fixed by position.
#[inline]
pub(crate) fn index_at(position: usize, extent: u64) -> i64 {
    (mix(position as u64) % extent.max(1)) as i64
}

/// The mask byte at `position`: 1 for `percent` of positions, fixed by position.
#[inline]
pub(crate) fn mask_at(position: usize, percent: u64) -> u8 {
    u8::from(mix(position as u64) % 100 < percent)
}

#[cfg(test)]
mod tests;
