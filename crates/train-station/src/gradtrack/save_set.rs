//! Save masks: which operands of an operation are kept for the reverse pass.

/// Set of operand ordinals, out of a fixed operand count, selected for saving.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SaveSet {
    /// No operand selected, out of the given count.
    None(usize),
    /// Every operand selected, out of the given count.
    All(usize),
    /// Explicit membership for the first 32 operands.
    Bits {
        /// Total operand count.
        len: usize,
        /// Membership bits indexed by operand ordinal.
        bits: u32,
    },
    /// Static membership flags indexed by operand ordinal.
    Mask(&'static [bool]),
}

/// Which input and output operands a [`Differentiation`](crate::gradtrack::Differentiation) keeps
/// for its VJP.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SaveRequirements {
    /// Input operands retained by the derivative declaration.
    pub inputs: SaveSet,
    /// Output operands retained by the derivative declaration.
    pub outputs: SaveSet,
}

impl SaveSet {
    #[inline]
    /// Selects no operand, out of `len`.
    pub const fn none(len: usize) -> Self {
        Self::None(len)
    }

    #[inline]
    /// Selects every one of `len` operands.
    pub const fn all(len: usize) -> Self {
        Self::All(len)
    }

    #[inline]
    /// Selects the operands whose bit is set in `bits`, out of `len`; ordinals beyond bit 31
    /// are not selected.
    pub const fn from_bits(len: usize, bits: u32) -> Self {
        Self::Bits { len, bits }
    }

    #[inline]
    /// Selects the operands whose flag in `mask` is true; the mask length is the operand
    /// count.
    pub const fn from_mask(mask: &'static [bool]) -> Self {
        Self::Mask(mask)
    }

    #[inline]
    /// Operand count, including unselected operands.
    pub const fn len(self) -> usize {
        match self {
            Self::None(len) | Self::All(len) | Self::Bits { len, .. } => len,
            Self::Mask(mask) => mask.len(),
        }
    }

    #[inline]
    /// Whether the operand count is zero.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    /// Whether the operand ordinal is selected.
    pub const fn contains(self, index: usize) -> bool {
        match self {
            Self::None(_) => false,
            Self::All(len) => index < len,
            Self::Bits { len, bits } => index < len && index < 32 && (bits & (1u32 << index)) != 0,
            Self::Mask(mask) => index < mask.len() && mask[index],
        }
    }

    /// Edge membership for recording. A requested plan still names bitset ordinals past 31.
    #[inline]
    pub(crate) const fn recorded_edge(self, index: usize, requested: bool) -> bool {
        if self.contains(index) {
            return true;
        }

        match self {
            Self::Bits { len, .. } => requested && index >= 32 && index < len,
            _ => false,
        }
    }
}

impl SaveRequirements {
    /// Saves no operands.
    pub const NONE: Self = Self {
        inputs: SaveSet::none(0),
        outputs: SaveSet::none(0),
    };

    #[inline]
    /// Combines an input mask and an output mask.
    pub const fn new(inputs: SaveSet, outputs: SaveSet) -> Self {
        Self { inputs, outputs }
    }
}
