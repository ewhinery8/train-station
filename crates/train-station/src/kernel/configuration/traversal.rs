//! Traversal and live elementwise geometry recorded on a configuration.

/// Traversal recorded on the configuration, not inferred later from a thread count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Traversal {
    /// Read equal-shape packed inputs and write a packed output.
    PackedElementwise,
    /// One input value reused across a contiguous output.
    ScalarSplat,
    /// One contiguous row reused across an outer axis.
    RowBroadcast,
    /// Contiguous or zero-stride inner span with outer strides.
    ContiguousInner,
    /// Read operands directly through general strides.
    StridedDirect,
    /// Traverse matrix row, column and contraction dimensions.
    MatmulMnk,
    /// Follow the canonical serial reduction traversal.
    ReductionSerial,
}

impl Traversal {
    /// Stable diagnostic name of the live traversal.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PackedElementwise => "packed-elementwise",
            Self::ScalarSplat => "scalar-splat",
            Self::RowBroadcast => "row-broadcast",
            Self::ContiguousInner => "contiguous-inner",
            Self::StridedDirect => "strided-direct",
            Self::MatmulMnk => "matmul-mnk",
            Self::ReductionSerial => "reduction-serial",
        }
    }

    /// Elementwise bodies are bandwidth-bound. Estimates, not measurements.
    #[inline]
    pub const fn elementwise_bandwidth(self) -> bool {
        matches!(
            self,
            Self::PackedElementwise
                | Self::ScalarSplat
                | Self::RowBroadcast
                | Self::ContiguousInner
                | Self::StridedDirect
        )
    }
}

/// Which live elementwise geometry a schedule actually runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum LiveSpan {
    Packed,
    ScalarSplat,
    RowBroadcast,
    ContiguousInner,
    General,
}
