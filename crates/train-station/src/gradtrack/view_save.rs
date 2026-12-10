//! Compact view and iterator-item saves, and the slice adjoint that reads them.

use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::layout::Layout;
use crate::ops::shared::scatter::slice::ScatterRequest;
use crate::ops::shared::sum::adjoint::layout_numel;
use crate::tensor::Tensor;

/// Save of one iterator item: where it sits in the tensor it was taken from.
///
/// The parent layout is shared by every item of one iterator, so an item costs one `Rc`
/// count and a position, not a layout clone.
#[derive(Clone)]
pub(crate) struct ItemSave {
    pub parent: Rc<Layout>,
    pub position: ItemPosition,
}

/// The cells of the parent an iterator item covers.
///
/// Two positions of one family are identical or disjoint; that is what lets a reverse pass
/// add them in place.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ItemPosition {
    /// One element at this flat row-major logical index of the parent shape.
    Element { index: usize },
    /// The sub-tensor of the parent that `select(dim, index)` would drop to.
    Slab { dim: usize, index: usize },
}

pub(crate) struct ViewSave {
    pub op: ViewOp,
    pub parent: Layout,
    pub perm: Box<[usize]>,
}

/// Recorded view adjoint. Inverse index map, not an extra element buffer.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ViewOp {
    ToDevice(crate::CatalogDeviceId),
    Reshape,
    Flatten,
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    Permute,
    SqueezeAll,
    Squeeze {
        dim: usize,
    },
    Unsqueeze {
        dim: usize,
    },
    Expand,
    Slice {
        dim: usize,
        start: usize,
        end: usize,
    },
    /// Drop `dim` at `index`. Inverse is a unit-length scatter.
    Select {
        dim: usize,
        index: usize,
    },
    /// Overlapping windows. Inverse scatter-adds each window.
    Unfold {
        dim: usize,
        size: usize,
        step: usize,
    },
    /// Basic index. Inverse is a store at the selected positions.
    Index(crate::ops::IndexAxes),
}

/// Scatter-add `gy` into zeros of the parent layout along a unit-step slice.
pub(crate) fn scatter_slice(gy: &Tensor, view: &ViewSave) -> Result<Tensor, TensorError> {
    let ViewOp::Slice { dim, start, end } = view.op else {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "slice adjoint requires a slice index map",
        ));
    };

    let parent_shape = view.parent.shape();
    let gy_shape = gy.shape();

    if gy_shape.len() != parent_shape.len() || dim >= parent_shape.len() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "slice adjoint rank does not match the parent",
        ));
    }

    let parent_numel = layout_numel(parent_shape);

    if gy.numel() == 0 || parent_numel == 0 {
        return crate::gradtrack::zeros_like_shape(gy, parent_shape);
    }

    let source_lease = Value::realize(gy.value())?;
    let scattered = crate::ops::shared::scatter::slice::scatter_pooled(ScatterRequest {
        source: gy,
        source_pointer: source_lease.as_ptr(),
        parent_shape,
        dim,
        start,
        end,
    });
    drop(source_lease);
    scattered
}

// A new inverse must not enlarge every persistent view save.
const _: () = assert!(std::mem::size_of::<ViewOp>() <= 32);
