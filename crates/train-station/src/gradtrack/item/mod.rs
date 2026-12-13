//! Recording and total adjoint of iterator items.
//!
//! An item is an alias of the tensor it was taken from. It carries an [`ItemSave`] (the parent
//! layout shared by its iterator and a position) instead of a composed `select`/`index` view
//! save, so recording costs one node and one small save, and the reverse pass can add every
//! item of one parent into a single buffer (`sparse.rs`) instead of building one parent-shaped
//! tensor per item.

use crate::error::TensorError;
use crate::tensor::Tensor;

use crate::gradtrack::graph::TrackRef;
use crate::gradtrack::saved::{SavedOrigin, SavedValue};
use crate::gradtrack::sparse::Scatter;
use crate::gradtrack::view_save::ItemSave;

/// Records `result` as the item of `source` that `item` describes.
pub(crate) fn record_item(source: &Tensor, result: &mut Tensor, item: ItemSave) {
    crate::gradtrack::recording::record_single(
        source,
        result,
        SavedValue::from_item(item, SavedOrigin::input(0), source.dtype().identity()),
    );
}

/// The save of `tensor` when it is exactly an iterator item: a recorded one-edge item node.
///
/// Anything computed from an item, a detached item or an untracked tensor has none. A clone
/// of an item is the same item.
pub(crate) fn item_save(tensor: &Tensor) -> Option<ItemSave> {
    match tensor.track()? {
        TrackRef::Node { node, ordinal: 0 } => node.item_save(),
        _ => None,
    }
}

/// The identity of the tensor the item `tensor` was taken from.
///
/// Call it only for a tensor `item_save` accepted: an item node has exactly one edge.
pub(crate) fn parent_track(tensor: &Tensor) -> Option<TrackRef> {
    match tensor.track()? {
        TrackRef::Node { node, .. } => node.edges().first().map(super::graph::Coupler::track_ref),
        TrackRef::Leaf { .. } => None,
    }
}

/// The parent-shaped cotangent of one item: `gy` at its position, `+0` everywhere else.
///
/// This is the item node's total VJP. The reverse pass does not call it: it adds the item
/// into the parent's shared buffer instead.
pub(crate) fn item_adjoint(item: &ItemSave, gy: &Tensor) -> Result<Tensor, TensorError> {
    Ok(Scatter::first(item, gy)?.finish())
}

#[cfg(test)]
mod tests;
