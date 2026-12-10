//! Save masks: which operands of an operation are kept for the reverse pass.

/// Shared fixed-arity save mask. Not a per-node allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SaveSet {
    /// No selected operands among the given arity.
    None(usize),
    /// Every operand among the given arity.
    All(usize),
    /// Explicit membership for at most the first 32 operands.
    Bits {
        /// Total operand arity.
        len: usize,
        /// Membership bits indexed by operand ordinal.
        bits: u32,
    },
    /// Static membership flags indexed by operand ordinal.
    Mask(&'static [bool]),
}

/// Which operands an operation saves. Shared per descriptor, not boxed per node.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SaveRequirements {
    /// Input operands retained by the derivative declaration.
    pub inputs: SaveSet,
    /// Output operands retained by the derivative declaration.
    pub outputs: SaveSet,
}

impl SaveSet {
    #[inline]
    /// Selects no operands while retaining the declared arity.
    pub const fn none(len: usize) -> Self {
        Self::None(len)
    }

    #[inline]
    /// Selects every operand of the declared arity.
    pub const fn all(len: usize) -> Self {
        Self::All(len)
    }

    #[inline]
    /// Uses bit membership; ordinals beyond bit 31 are not selected.
    pub const fn from_bits(len: usize, bits: u32) -> Self {
        Self::Bits { len, bits }
    }

    #[inline]
    /// Uses a shared static flag per operand.
    pub const fn from_mask(mask: &'static [bool]) -> Self {
        Self::Mask(mask)
    }

    #[inline]
    /// Declared operand arity, including unselected operands.
    pub const fn len(self) -> usize {
        match self {
            Self::None(len) | Self::All(len) | Self::Bits { len, .. } => len,
            Self::Mask(mask) => mask.len(),
        }
    }

    #[inline]
    /// Whether the declared arity is zero, regardless of membership.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    /// Whether the operand ordinal belongs to the set.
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
    /// No input or output operands.
    pub const NONE: Self = Self {
        inputs: SaveSet::none(0),
        outputs: SaveSet::none(0),
    };

    #[inline]
    /// Combines the input and output save masks.
    pub const fn new(inputs: SaveSet, outputs: SaveSet) -> Self {
        Self { inputs, outputs }
    }
}
