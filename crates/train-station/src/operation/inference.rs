//! Borrowed input metadata and owned inference results.

use std::borrow::Borrow;

use crate::dtype::DtypeIdentity;
use crate::layout::Layout;
use crate::runtime::DeviceIdentity;

/// Shape, dtype, and device metadata for inference and kernel selection.
///
/// Input specs borrow an existing [`Layout`]. Inferred outputs own a layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorSpec<L = Layout> {
    /// Element identity used for inference and kernel selection.
    pub dtype: DtypeIdentity,
    /// Owned or borrowed address mapping and logical shape.
    pub layout: L,
    /// Device kind on which the tensor resides.
    pub device: DeviceIdentity,
}

impl<L> TensorSpec<L> {
    #[inline]
    /// Combines the supplied dtype, layout and device metadata.
    pub const fn new(dtype: DtypeIdentity, layout: L, device: DeviceIdentity) -> Self {
        Self {
            dtype,
            layout,
            device,
        }
    }
}

impl<L: Borrow<Layout>> TensorSpec<L> {
    #[inline]
    /// Logical axis extents in layout order.
    pub fn shape(&self) -> &[usize] {
        self.layout.borrow().shape()
    }

    #[inline]
    /// Number of logical axes.
    pub fn rank(&self) -> usize {
        self.layout.borrow().rank()
    }

    #[inline]
    /// Borrows the tensor's full address mapping.
    pub fn layout_ref(&self) -> &Layout {
        self.layout.borrow()
    }
}

impl TensorSpec<Layout> {
    #[inline]
    /// Borrows this spec's layout without copying it.
    pub fn as_borrowed(&self) -> TensorSpec<&Layout> {
        TensorSpec {
            dtype: self.dtype,
            layout: &self.layout,
            device: self.device,
        }
    }
}

/// Inferred outputs. One or two specs stay inline; larger arities spill.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InferredOutputs {
    /// No outputs.
    Empty,
    /// One owned output spec.
    One(TensorSpec),
    /// Two owned output specs.
    Two([TensorSpec; 2]),
    /// Heap spill above two outputs.
    Many(Vec<TensorSpec>),
}

impl InferredOutputs {
    #[inline]
    /// An inference result with no output tensors.
    pub const fn empty() -> Self {
        Self::Empty
    }

    #[inline]
    /// Stores one output specification inline.
    pub const fn one(spec: TensorSpec) -> Self {
        Self::One(spec)
    }

    #[inline]
    /// Stores two ordered output specifications inline.
    pub const fn two(first: TensorSpec, second: TensorSpec) -> Self {
        Self::Two([first, second])
    }

    #[inline]
    /// Number of tensors inference will publish.
    pub fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Two(_) => 2,
            Self::Many(specs) => specs.len(),
        }
    }

    #[inline]
    /// Whether inference publishes no tensors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn into_consist(self) -> crate::consist::Consist<TensorSpec> {
        match self {
            Self::Empty => crate::consist::Consist::Empty,
            Self::One(spec) => crate::consist::Consist::One([spec]),
            Self::Two(specs) => crate::consist::Consist::Two(specs),
            Self::Many(specs) => crate::consist::Consist::from_vec(specs),
        }
    }
}
