//! ISA lane width, tail strategy and operand packing chosen by a configuration.

/// ISA lane width chosen by a complete configuration. Not an ISA ranking.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IsaLane {
    /// One scalar element per lane group.
    Scalar,
    /// A 128-bit SSE register lane group.
    Sse,
    /// A 256-bit AVX2 register lane group.
    Avx2,
    /// A 512-bit AVX-512 register lane group.
    Avx512,
}

impl IsaLane {
    /// F32 elements in one register, or one for scalar execution.
    #[inline]
    pub const fn width(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Sse => 4,
            Self::Avx2 => 8,
            Self::Avx512 => 16,
        }
    }

    /// Elements of `element_bytes` in one register: [`Self::width`] counts F32 lanes,
    /// so an 8-byte element has half as many.
    #[inline]
    pub const fn lanes(self, element_bytes: usize) -> usize {
        match self {
            Self::Scalar => 1,
            _ => self.width() * 4 / if element_bytes == 0 { 4 } else { element_bytes },
        }
    }

    /// Stable diagnostic name of the chosen ISA lane group.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse => "sse",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

/// Finite tail strategy. ISA width alone cannot select this.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TailStrategy {
    /// Finish elements outside full vectors with scalar work.
    ScalarCleanup,
    /// Finish an edge using a narrower vector body.
    NarrowerVector,
    /// Mask inactive lanes of the edge vector.
    MaskedEdge,
    /// Use a smaller tile for the output edge.
    SmallerEdgeTile,
}

impl TailStrategy {
    /// Stable diagnostic name of the edge strategy.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarCleanup => "scalar-cleanup",
            Self::NarrowerVector => "narrower-vector",
            Self::MaskedEdge => "masked-edge",
            Self::SmallerEdgeTile => "edge-tile",
        }
    }
}

/// Operand packing and panel ownership of the configured body.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PackingChoice {
    /// Read operands through their bound layouts without packing panels.
    Direct,
    /// Use packed panels shared by the configured team.
    SharedPanel,
    /// Bounded panels owned by each output tile, without inter-worker sharing.
    PrivatePanel,
}

impl PackingChoice {
    /// Stable diagnostic name of the operand representation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::SharedPanel => "shared-panel",
            Self::PrivatePanel => "private-panel",
        }
    }
}
