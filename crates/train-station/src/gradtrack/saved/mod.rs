//! Saved tensors, save origins, and invocation attributes kept for the reverse pass.

use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::view_save::{ItemSave, ViewSave};
use crate::layout::Layout;
pub(crate) use crate::operation::InvocationAttributes as SavedAttributes;
use crate::runtime::CatalogDeviceId;
use crate::tensor::Tensor;

/// Identifies a saved operand: an input or output of the recorded operation, and its ordinal.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SavedOrigin {
    kind: SavedOriginKind,
    ordinal: usize,
}

/// Whether a [`SavedOrigin`] names an input or an output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SavedOriginKind {
    /// Original input operand.
    Input,
    /// Original output value.
    Output,
}

/// Operand saved for the reverse pass: its data, or only its layout and dtype.
///
/// It carries no gradient history, unlike a [`Tensor`]. Get the data with [`Self::tensor`].
pub struct SavedValue {
    data: SavedData,
    origin: SavedOrigin,
    dtype: crate::dtype::DtypeIdentity,
    device: Option<CatalogDeviceId>,
}

pub(crate) enum SavedData {
    Value(Rc<Value>),
    Layout(Layout),
    View(Box<ViewSave>),
    Item(ItemSave),
}

const _: () = assert!(
    std::mem::size_of::<SavedData>() <= std::mem::size_of::<Layout>() + 16,
    "an item save must stay smaller than the layout save it replaces"
);

/// Element buffer, layout, or view map actually retained for one origin.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum RetainedSave {
    Tensor,
    Layout,
    View,
}

impl SavedOrigin {
    #[inline]
    /// Identifies an original input operand by ordinal.
    pub const fn input(ordinal: usize) -> Self {
        Self {
            kind: SavedOriginKind::Input,
            ordinal,
        }
    }

    #[inline]
    /// Identifies an original output value by ordinal.
    pub const fn output(ordinal: usize) -> Self {
        Self {
            kind: SavedOriginKind::Output,
            ordinal,
        }
    }

    #[inline]
    /// Whether this origin belongs to the inputs or outputs.
    pub const fn kind(self) -> SavedOriginKind {
        self.kind
    }

    #[inline]
    /// Position in the original input or output list.
    pub const fn ordinal(self) -> usize {
        self.ordinal
    }
}

impl SavedValue {
    pub(crate) fn snapshot(&self, origin: SavedOrigin) -> Self {
        let data = match &self.data {
            SavedData::Value(value) => SavedData::Value(Rc::clone(value)),
            SavedData::Layout(layout) => SavedData::Layout(layout.clone()),
            SavedData::View(view) => SavedData::View(Box::new(ViewSave {
                op: view.op.clone(),
                parent: view.parent.clone(),
                perm: view.perm.clone(),
            })),
            SavedData::Item(item) => SavedData::Item(item.clone()),
        };

        Self {
            data,
            origin,
            dtype: self.dtype,
            device: self.device,
        }
    }

    pub(crate) fn from_value(value: &Rc<Value>, origin: SavedOrigin) -> Self {
        value.pin_save();
        Self {
            data: SavedData::Value(Rc::clone(value)),
            dtype: value
                .runtime()
                .dtype(value.dtype())
                .expect("saved installed dtype")
                .identity(),
            origin,
            device: Some(value.device().id()),
        }
    }

    /// Synthetic layout save. Operand captures qualify it with their exact device.
    pub(crate) fn from_layout(
        layout: Layout,
        origin: SavedOrigin,
        dtype: crate::dtype::DtypeIdentity,
    ) -> Self {
        Self {
            data: SavedData::Layout(layout),
            dtype,
            origin,
            device: None,
        }
    }

    pub(crate) fn from_view(
        view: ViewSave,
        origin: SavedOrigin,
        dtype: crate::dtype::DtypeIdentity,
    ) -> Self {
        Self {
            data: SavedData::View(Box::new(view)),
            dtype,
            origin,
            device: None,
        }
    }

    pub(crate) fn from_item(
        item: ItemSave,
        origin: SavedOrigin,
        dtype: crate::dtype::DtypeIdentity,
    ) -> Self {
        Self {
            data: SavedData::Item(item),
            dtype,
            origin,
            device: None,
        }
    }

    /// Qualifies metadata without retaining the original operand's backing.
    #[inline]
    pub(crate) fn with_device(mut self, device: CatalogDeviceId) -> Self {
        self.device = Some(device);
        self
    }

    pub(super) fn validate_contribution(
        &self,
        gradient: &Tensor,
        cotangent: &Tensor,
    ) -> Result<(), TensorError> {
        // Recording proves one owner for the inputs and outputs. Unqualified saves
        // at a backward boundary come from CPU-only compiled training::bound_specs.
        let device = self.device.unwrap_or_else(|| cotangent.device().id());

        if gradient.shape() != self.layout().shape()
            || !gradient.dtype().caps().is_differentiable()
            || gradient.dtype().identity() != self.dtype
            || gradient.layout().element_stride() != self.layout().element_stride()
            || gradient.device().id() != device
            || !gradient
                .value()
                .runtime()
                .same_owner(cotangent.value().runtime())
        {
            return Err(TensorError::gradient(
                "VJP contribution shape, dtype, owner or device does not match original input",
            ));
        }
        Ok(())
    }

    #[inline]
    /// The operand this save came from.
    pub const fn origin(&self) -> SavedOrigin {
        self.origin
    }

    /// Dtype identity of the saved operand, also available for metadata-only saves.
    #[inline]
    pub const fn dtype(&self) -> crate::dtype::DtypeIdentity {
        self.dtype
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn retained(&self) -> RetainedSave {
        match &self.data {
            SavedData::Value(_) => RetainedSave::Tensor,
            SavedData::Layout(_) => RetainedSave::Layout,
            SavedData::View(_) | SavedData::Item(_) => RetainedSave::View,
        }
    }

    #[inline]
    /// Layout of the saved operand, also available for metadata-only saves.
    pub fn layout(&self) -> &Layout {
        match &self.data {
            SavedData::Value(value) => value.layout(),
            SavedData::Layout(layout) => layout,
            SavedData::View(view) => &view.parent,
            SavedData::Item(item) => &item.parent,
        }
    }

    /// Returns the saved data as a detached tensor, for VJP authors.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if this save is metadata-only.
    pub fn tensor(&self) -> Result<Tensor, TensorError> {
        match &self.data {
            SavedData::Value(value) => Ok(Tensor::from_value(Rc::clone(value))),
            SavedData::Layout(_) | SavedData::View(_) | SavedData::Item(_) => {
                Err(TensorError::new(
                    ErrorKind::Gradient,
                    "saved operand is metadata, not a tensor buffer",
                ))
            }
        }
    }

    /// The iterator-item position this save records, if it is one.
    #[inline]
    pub(crate) fn item(&self) -> Option<&ItemSave> {
        match &self.data {
            SavedData::Item(item) => Some(item),
            _ => None,
        }
    }

    pub(crate) fn view(&self) -> Result<&ViewSave, TensorError> {
        match &self.data {
            SavedData::View(view) => Ok(view.as_ref()),
            _ => Err(TensorError::new(
                ErrorKind::Gradient,
                "saved operand is not a view index map",
            )),
        }
    }
}

/// Immutable invocation state kept only while backward history is available.
#[derive(Clone)]
pub(super) struct SavedState {
    values: Option<Rc<[SavedValue]>>,
    pub attributes: SavedAttributes,
}

impl SavedState {
    pub(super) fn new(
        values: crate::consist::Consist<SavedValue>,
        attributes: SavedAttributes,
    ) -> Self {
        Self {
            values: (!values.is_empty()).then(|| values.into_rc_slice()),
            attributes,
        }
    }

    #[inline]
    pub(super) fn values(&self) -> &[SavedValue] {
        self.values.as_deref().unwrap_or_default()
    }
}

/// Take saves into the reverse-mode pass. Consumes the node unless retention was requested.
pub(super) fn pick_up(saved: &mut Option<SavedState>, retain: bool) -> SavedState {
    if retain {
        saved.clone().expect("available saved state")
    } else {
        saved.take().expect("available saved state")
    }
}

/// Drop consumed saves after the pass.
pub(super) fn set_out(saves: SavedState) {
    drop(saves);
}

#[cfg(test)]
mod tests;
