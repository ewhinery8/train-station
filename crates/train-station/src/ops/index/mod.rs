//! Basic indexing. `index` is a view; `set_index_` snapshots then rebinds.

mod assign;
mod backward;
mod forward;
mod plan;
mod region_tiles;
mod spec;
#[cfg(test)]
mod tests;

use crate::error::TensorError;
use crate::gradtrack::{ViewOp, ViewSave};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

#[cfg(test)]
pub(crate) use assign::AssignIndex;
pub(crate) use backward::index_adjoint;
pub(crate) use plan::IndexAxes;
pub use spec::IndexSpec;

pub(crate) fn install_index(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    assign::install_assign(builder)
}

impl Tensor {
    /// Basic index: integer, slice, ellipsis, and new axis.
    ///
    /// The result aliases this allocation. An integer drops its axis. A slice
    /// may have a negative step. One ellipsis fills the axes the other specs
    /// do not name; omitted trailing axes are full slices. This does not gather
    /// with a tensor index or a boolean mask.
    ///
    /// # Errors
    ///
    /// [`crate::ErrorKind::Index`] for two ellipsis specs, a zero step, an
    /// out-of-range integer, too many indices, or overflowing index arithmetic.
    /// [`crate::ErrorKind::Layout`] when a byte offset or stride overflows.
    pub fn index(&self, specs: &[IndexSpec]) -> Result<Self, TensorError> {
        let plan::Resolved { axes, layout } = plan::resolve(self.layout(), specs)?;
        self.alias_view(layout, || ViewSave {
            op: ViewOp::Index(IndexAxes::from(axes.as_slice())),
            parent: self.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
    }

    /// Replace the indexed region, then rebind this handle.
    ///
    /// `value` may broadcast onto the region, including a leading size-1 axis.
    /// This handle's shape does not change. The write lands in a new logical
    /// buffer, so other views of the previous allocation stay unchanged. A
    /// negative step does not by itself visit an element twice; if a selection
    /// did, the later logical position would win. A failed check returns before
    /// that rebind.
    ///
    /// `value` must have this tensor's dtype. PyTorch casts a differing dtype
    /// on assignment; this returns [`crate::ErrorKind::Dtype`].
    ///
    /// # Errors
    ///
    /// The [`Self::index`] index errors, plus shape, dtype, device, and runtime
    /// mismatches. [`crate::ErrorKind::Gradient`] when this is a requires-grad
    /// leaf while recording is on.
    pub fn set_index_(&mut self, specs: &[IndexSpec], value: &Tensor) -> Result<(), TensorError> {
        assign::set_index(self, specs, value)
    }
}

/// Apply a previously checked basic-index map to the cotangent's live layout.
pub(crate) fn index_from_axes(source: &Tensor, axes: &IndexAxes) -> Result<Tensor, TensorError> {
    let layout = plan::view_layout(axes.axes(), source.layout())?;
    source
        .alias_view(layout, || ViewSave {
            op: ViewOp::Index(axes.clone()),
            parent: source.layout().clone(),
            perm: Box::from([]),
        })
        .finish_immediate()
}
