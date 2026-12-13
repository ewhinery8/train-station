//! The saved tensors one adjoint call reads, realized for the length of the call.

use crate::execution::Value;
use crate::gradtrack::{RequestedVjp, SavedOrigin, SavedValue};
use crate::memory::StorageLease;
use crate::ops::{
    scaled_dot_product_attention::shape::{Geometry, Mask, Source},
    scaled_dot_product_attention::{Attention, MaskKind},
};
use crate::tensor::Layout;
use crate::{ErrorKind, Tensor, TensorError};

/// Saved tensors and storage leases the adjoint reads; the leases keep every pointer valid.
pub(super) struct Operands<'request> {
    tensors: [Tensor; 3],
    leases: Vec<StorageLease>,
    value_saved: &'request SavedValue,
    value: Option<(Tensor, StorageLease)>,
    mask: Option<(Tensor, StorageLease)>,
    pub(super) seed: &'request Tensor,
    seed_lease: StorageLease,
}

impl<'request> Operands<'request> {
    pub(super) fn realize(
        attributes: &Attention,
        request: RequestedVjp<'request>,
        weighs: bool,
    ) -> Result<Self, TensorError> {
        let find = |origin| {
            request
                .saved(origin)
                .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "attention save is missing"))?
                .tensor()
        };
        let tensors = [
            find(SavedOrigin::input(0))?,
            find(SavedOrigin::input(1))?,
            find(SavedOrigin::output(1))?,
        ];
        let value_saved = request.saved(SavedOrigin::input(2)).ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "attention value metadata is missing")
        })?;
        let value_tensor = weighs.then(|| value_saved.tensor()).transpose()?;
        let value_lease = value_tensor
            .as_ref()
            .map(|value| Value::realize(value.value()))
            .transpose()?;
        let leases = tensors
            .iter()
            .map(|tensor| Value::realize(tensor.value()))
            .collect::<Result<Vec<_>, _>>()?;
        let mask_tensor = (attributes.mask != MaskKind::None)
            .then(|| find(SavedOrigin::input(3)))
            .transpose()?;
        let mask_lease = mask_tensor
            .as_ref()
            .map(|tensor| Value::realize(tensor.value()))
            .transpose()?;
        let seed = request.cotangents().first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "attention cotangent is missing")
        })?;
        let seed_lease = Value::realize(seed.value())?;

        Ok(Self {
            tensors,
            leases,
            value_saved,
            value: value_tensor.zip(value_lease),
            mask: mask_tensor.zip(mask_lease),
            seed,
            seed_lease,
        })
    }

    pub(super) fn geometry(&self) -> Geometry<'_> {
        Geometry::bound(
            self.seed.layout(),
            self.tensors[1].layout(),
            self.tensors[0].layout(),
        )
    }

    pub(super) fn source(&self, ordinal: usize) -> Source<'_> {
        Source {
            pointer: self.leases[ordinal].as_ptr(),
            layout: self.tensors[ordinal].layout(),
        }
    }

    pub(super) fn value(&self) -> Option<Source<'_>> {
        self.value.as_ref().map(|(value, lease)| Source {
            pointer: lease.as_ptr(),
            layout: value.layout(),
        })
    }

    pub(super) fn seed(&self) -> Source<'_> {
        Source {
            pointer: self.seed_lease.as_ptr(),
            layout: self.seed.layout(),
        }
    }

    pub(super) fn mask(&self, kind: MaskKind) -> Option<Mask<'_>> {
        self.mask.as_ref().map(|(tensor, lease)| Mask {
            source: Source {
                pointer: lease.as_ptr(),
                layout: tensor.layout(),
            },
            kind,
        })
    }

    /// The saved row statistics: the forward's own packed output.
    pub(super) fn statistics(&self) -> *const f32 {
        let layout = self.tensors[2].layout();
        debug_assert!(layout.is_contiguous());
        // SAFETY: the offset is inside the realized statistics storage.
        unsafe { self.leases[2].as_ptr().add(layout.byte_offset()).cast() }
    }

    /// Layout of the gradient for one input ordinal (the value save keeps only metadata).
    pub(super) fn gradient_layout(&self, ordinal: usize) -> &Layout {
        if ordinal == 3 {
            self.mask
                .as_ref()
                .expect("float mask input exists")
                .0
                .layout()
        } else if ordinal == 2 {
            self.value_saved.layout()
        } else {
            self.tensors[ordinal].layout()
        }
    }
}
