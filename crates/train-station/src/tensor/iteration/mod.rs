//! Zero-copy iteration over a tensor and tracked collection back into one.
//!
//! An item is an alias of the owner: the same storage under a lower-rank layout, so iterating
//! copies no element buffer and never evaluates a deferred owner. A tracked item records one
//! node with a small position save (`gradtrack/item.rs`) whose reverse pass adds into one
//! shared buffer, so `N` items of an `M`-element tensor cost `O(N + M)` backward.
//!
//! [`TensorIteratorExt::collect_tensor`] stacks the items. It returns the original tensor
//! instead only when the items themselves prove they are all of it, in order, unchanged.

use std::iter::FusedIterator;
use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{
    ItemPosition, ItemSave, TrackRef, is_highball, item_save, parent_track, record_item,
};
use crate::layout::{Layout, LogicalCursor, wrap_dim};
use crate::ops::select_layout;
use crate::tensor::Tensor;

#[cfg(test)]
mod tests;

/// Rank-0 views of a tensor in logical row-major order. See [`Tensor::iter`].
#[derive(Clone)]
pub struct TensorIterator {
    owner: Tensor,
    /// The owner's layout, shared by every tracked item; made with the first of them.
    group: Option<Rc<Layout>>,
    front: LogicalCursor,
    back: LogicalCursor,
    remaining: usize,
}

/// Lower-rank views of a tensor, one per position of one axis. See [`Tensor::iter_axis`].
#[derive(Clone)]
pub struct TensorAxisIterator {
    owner: Tensor,
    group: Option<Rc<Layout>>,
    /// The item at index 0; absent for an empty axis, which has no valid item layout.
    item: Option<Layout>,
    dim: usize,
    stride: isize,
    front: usize,
    back: usize,
}

impl Tensor {
    /// Owned iterator over rank-0 views in logical row-major order.
    ///
    /// Items share this tensor's storage and copy no element buffer. A deferred tensor stays
    /// unevaluated. With gradient recording on and this tensor tracked, each item carries its
    /// selection derivative, so backward through items adds each cotangent at the item's
    /// position. The iterator owns a handle to the tensor as it is now; mutating a leaf
    /// afterwards makes a later `backward` through these items fail with a generation error.
    /// A rank-0 tensor yields itself once; an empty tensor yields nothing. The iterator cannot
    /// fail. Item derivatives support every builtin floating and complex dtype.
    pub fn iter(&self) -> TensorIterator {
        let layout = self.layout();
        let numel = layout.numel();

        let (front, back) = if numel == 0 {
            (LogicalCursor::EMPTY, LogicalCursor::EMPTY)
        } else {
            (
                LogicalCursor::at(layout, 0),
                LogicalCursor::at(layout, numel - 1),
            )
        };

        TensorIterator {
            owner: self.clone(),
            group: None,
            front,
            back,
            remaining: numel,
        }
    }

    /// Owned iterator over the views `select(axis, i)` for `i` in `0..shape[axis]`.
    ///
    /// Same sharing, laziness and recording as [`Self::iter`]. Negative `axis` wraps.
    /// An empty axis yields no items without constructing a selected layout.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for a rank-0 tensor or an out-of-range axis.
    pub fn iter_axis(&self, axis: isize) -> Result<TensorAxisIterator, TensorError> {
        if self.rank() == 0 {
            return Err(TensorError::new(
                ErrorKind::Index,
                "iter_axis cannot be applied to a 0-dim tensor",
            ));
        }

        let dim = wrap_dim(axis, self.rank())?;
        let length = self.shape()[dim];
        let item = if length == 0 {
            None
        } else {
            Some(select_layout(self.layout(), dim, 0)?)
        };

        Ok(TensorAxisIterator {
            owner: self.clone(),
            group: None,
            item,
            dim,
            stride: self.layout().byte_strides()[dim],
            front: 0,
            back: length,
        })
    }
}

/// An alias of `owner` under `layout`, tracked as the item at `position` when recording.
fn make_item(owner: &Tensor, group: &mut Option<Rc<Layout>>, at: (Layout, ItemPosition)) -> Tensor {
    let (layout, position) = at;
    let mut item = Tensor::from_value(Value::alias_layout(owner.value(), layout));

    if is_highball() && owner.track().is_some() {
        let parent = Rc::clone(group.get_or_insert_with(|| Rc::new(owner.layout().clone())));
        record_item(owner, &mut item, ItemSave { parent, position });
    }

    #[cfg(test)]
    tests::constructed(&item);

    item
}

impl TensorIterator {
    #[inline]
    fn item_at(&mut self, index: usize, offset: usize) -> Tensor {
        let layout = Layout::point(offset, self.owner.layout().element_stride());
        let position = ItemPosition::Element { index };
        make_item(&self.owner, &mut self.group, (layout, position))
    }
}

impl Iterator for TensorIterator {
    type Item = Tensor;

    #[inline]
    fn next(&mut self) -> Option<Tensor> {
        if self.remaining == 0 {
            return None;
        }

        let (index, offset) = (self.front.index(), self.front.offset());
        self.remaining -= 1;
        if self.remaining > 0 {
            self.front.advance(self.owner.layout());
        }

        Some(self.item_at(index, offset))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    #[inline]
    fn count(self) -> usize {
        self.remaining
    }

    #[inline]
    fn last(mut self) -> Option<Tensor> {
        self.next_back()
    }

    fn nth(&mut self, n: usize) -> Option<Tensor> {
        if n >= self.remaining {
            self.remaining = 0;
            return None;
        }

        if n > 0 {
            self.front = LogicalCursor::at(self.owner.layout(), self.front.index() + n);
            self.remaining -= n;
        }

        self.next()
    }
}

impl DoubleEndedIterator for TensorIterator {
    #[inline]
    fn next_back(&mut self) -> Option<Tensor> {
        if self.remaining == 0 {
            return None;
        }

        let (index, offset) = (self.back.index(), self.back.offset());
        self.remaining -= 1;
        if self.remaining > 0 {
            self.back.retreat(self.owner.layout());
        }

        Some(self.item_at(index, offset))
    }

    fn nth_back(&mut self, n: usize) -> Option<Tensor> {
        if n >= self.remaining {
            self.remaining = 0;
            return None;
        }

        if n > 0 {
            self.back = LogicalCursor::at(self.owner.layout(), self.back.index() - n);
            self.remaining -= n;
        }

        self.next_back()
    }
}

impl ExactSizeIterator for TensorIterator {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl FusedIterator for TensorIterator {}

impl TensorAxisIterator {
    #[inline]
    fn item_at(&mut self, index: usize) -> Tensor {
        let shift = self.stride.wrapping_mul(index as isize);
        let item = self
            .item
            .as_ref()
            .expect("a nonempty axis has an item layout");
        let layout = item.rebased(item.byte_offset().wrapping_add_signed(shift));

        let position = ItemPosition::Slab {
            dim: self.dim,
            index,
        };

        make_item(&self.owner, &mut self.group, (layout, position))
    }
}

impl Iterator for TensorAxisIterator {
    type Item = Tensor;

    #[inline]
    fn next(&mut self) -> Option<Tensor> {
        if self.front == self.back {
            return None;
        }

        self.front += 1;
        Some(self.item_at(self.front - 1))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back - self.front;
        (remaining, Some(remaining))
    }

    #[inline]
    fn count(self) -> usize {
        self.back - self.front
    }

    #[inline]
    fn last(mut self) -> Option<Tensor> {
        self.next_back()
    }

    fn nth(&mut self, n: usize) -> Option<Tensor> {
        if n >= self.back - self.front {
            self.front = self.back;
            return None;
        }
        self.front += n;
        self.next()
    }
}

impl DoubleEndedIterator for TensorAxisIterator {
    #[inline]
    fn next_back(&mut self) -> Option<Tensor> {
        if self.front == self.back {
            return None;
        }

        self.back -= 1;
        Some(self.item_at(self.back))
    }

    fn nth_back(&mut self, n: usize) -> Option<Tensor> {
        if n >= self.back - self.front {
            self.back = self.front;
            return None;
        }

        self.back -= n;
        self.next_back()
    }
}

impl ExactSizeIterator for TensorAxisIterator {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for TensorAxisIterator {}

mod sealed {
    use crate::error::TensorError;
    use crate::tensor::Tensor;

    pub trait Sealed {
        fn into_result(self) -> Result<Tensor, TensorError>;
    }

    impl Sealed for Tensor {
        #[inline]
        fn into_result(self) -> Result<Tensor, TensorError> {
            Ok(self)
        }
    }

    impl Sealed for Result<Tensor, TensorError> {
        #[inline]
        fn into_result(self) -> Result<Tensor, TensorError> {
            self
        }
    }
}

/// An iterator item [`TensorIteratorExt::collect_tensor`] accepts: a [`Tensor`] or a
/// `Result<Tensor, TensorError>`. Sealed.
pub trait TensorItem: sealed::Sealed {}

impl TensorItem for Tensor {}
impl TensorItem for Result<Tensor, TensorError> {}

/// Collection of tensor items into one tensor.
pub trait TensorIteratorExt: Iterator + Sized {
    /// Stacks the items along a new axis `axis`, promoting to a common dtype like
    /// [`Tensor::stack`].
    ///
    /// Items may be filtered, reordered or computed from; gradients flow to their sources. The
    /// first `Err` item ends the collection and is returned unchanged; later items are never
    /// pulled. When the items prove, by their own recorded identity, that they are every item
    /// of one tracked [`Tensor::iter`] or [`Tensor::iter_axis`] in order and unchanged, the
    /// result can reuse that tensor's view and gradient edge instead of a copy. Recorded
    /// collection keeps item edges when their handles or graph edges have escaped, retention
    /// was requested, or history was consumed. Otherwise this result aliases
    /// the source, so [`Tensor::host_read`] of it can need [`Tensor::contiguous`] first, as
    /// for any view. Equal adjacent addresses, equal values or a transformed copy never
    /// qualify.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for an empty sequence (no dtype or component shape exists) or
    /// unequal item shapes, [`ErrorKind::Index`] for `axis`, [`ErrorKind::Dtype`] for an
    /// unsupported common dtype, [`ErrorKind::Device`] for unsupported placement, or the
    /// first `Err` item. Differing item dtypes use Stack's common-dtype promotion.
    fn collect_tensor(self, axis: isize) -> Result<Tensor, TensorError>
    where
        Self::Item: TensorItem;
}

impl<I: Iterator> TensorIteratorExt for I {
    fn collect_tensor(self, axis: isize) -> Result<Tensor, TensorError>
    where
        I::Item: TensorItem,
    {
        let mut tensors = Vec::with_capacity(self.size_hint().0.min(MAX_RESERVED_ITEMS));
        let mut proof = Proof::Open {
            group: None,
            kind: Kind::Element,
        };
        #[cfg(test)]
        let mut held_nodes = 0;

        for item in self {
            let tensor = sealed::Sealed::into_result(item)?;
            proof.observe(&tensor, tensors.len());
            tensors.push(tensor);
            #[cfg(test)]
            tests::retained(
                tensors.last().expect("just pushed an item"),
                (tensors.len(), tensors.capacity()),
                &mut held_nodes,
            );
        }

        let Some(first) = tensors.first() else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "collect_tensor of an empty sequence has no dtype or component shape",
            ));
        };
        let axis = wrap_dim(axis, first.rank() + 1)?;
        if let Some(source) = proof.source(&tensors, axis) {
            return source;
        }

        let refs: Vec<&Tensor> = tensors.iter().collect();
        #[cfg(test)]
        tests::references(refs.capacity());
        Tensor::stack(&refs, axis as isize)
    }
}

/// Items reserved up front for an iterator that reports a large lower bound.
const MAX_RESERVED_ITEMS: usize = 4096;

/// Which family of positions the sequence so far consists of.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Kind {
    Element,
    Slab(usize),
}

/// Whether every item so far is, in order, item `i` of one iterator over one tensor.
enum Proof {
    Open {
        group: Option<Rc<Layout>>,
        kind: Kind,
    },
    Failed,
}

impl Proof {
    /// Folds in the `index`-th item of the sequence.
    fn observe(&mut self, tensor: &Tensor, index: usize) {
        let Self::Open { group, kind } = self else {
            return;
        };
        let Some(save) = item_save(tensor) else {
            *self = Self::Failed;
            return;
        };

        let item_kind = match save.position {
            ItemPosition::Element { .. } => Kind::Element,
            ItemPosition::Slab { dim, .. } => Kind::Slab(dim),
        };
        let position = match save.position {
            ItemPosition::Element { index } | ItemPosition::Slab { index, .. } => index,
        };
        let same_iterator = match group {
            Some(group) => Rc::ptr_eq(group, &save.parent) && *kind == item_kind,
            None => true,
        };

        if !same_iterator || position != index {
            *self = Self::Failed;
        } else if group.is_none() {
            *group = Some(save.parent);
            *kind = item_kind;
        }
    }
}

impl Proof {
    /// The source tensor's view when `tensors` are, as proven, all of its items in order and
    /// stacking on `axis` puts them back where they were; `None` means stack them.
    fn source(self, tensors: &[Tensor], axis: usize) -> Option<Result<Tensor, TensorError>> {
        let Self::Open {
            group: Some(group),
            kind,
        } = self
        else {
            return None;
        };

        let complete = match kind {
            Kind::Element => tensors.len() == group.numel() && axis == 0,
            Kind::Slab(dim) => tensors.len() == group.shape()[dim] && axis == dim,
        };
        let flat = [group.numel()];

        if !complete || (kind == Kind::Element && group.shape() != flat && !group.is_contiguous()) {
            return None;
        }

        // Adapters can retain, share or consume an earlier item after `observe` accepted it.
        // Only the collector's sole, unretained live node can become an unobservable edge.
        let recording = is_highball();
        if tensors.iter().any(|tensor| {
            matches!(tensor.track(), Some(TrackRef::Node { node, ordinal })
                if node.consumed()
                    || (recording && (Rc::strong_count(node) > 1
                        || node.retain_grad_requested(*ordinal))))
        }) {
            return None;
        }

        let first = &tensors[0];
        let value = Value::alias_layout(first.value(), (*group).clone());
        let mut source = Tensor::from_value(value);
        if recording {
            source.set_track(parent_track(first));
        }

        Some(match kind {
            Kind::Element if group.shape() != flat => source.reshape(&flat),
            _ => source.finish_immediate(),
        })
    }
}
