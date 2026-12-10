//! Masked scalar fill, with functional broadcasting and snapshot mutation.

mod kernels;
mod scalar;
#[cfg(test)]
mod tests;

pub use kernels::cpu::{MaskedFillCpuAvx2Kernel, MaskedFillCpuKernel, MaskedFillCpuSseKernel};
pub use scalar::MaskedFillValue;

use crate::dtype::{BOOL_DTYPE, NUMERIC_DTYPES, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveRequirements,
    SaveSet, SavedOrigin, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::index_lines::{first_cotangent, fits_target, saved_input};
use crate::ops::shared::predicate::{CPU_DEVICES, PAIR_EDGES, PAIR_SAVE};
use crate::ops::shared::scatter::adjoint::index_save;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Functional `masked_fill_`: a packed copy of the target with `value` where
/// the mask is true. [`Tensor::masked_fill_`] rebinds the handle to it.
///
/// Inputs are the target and the Bool mask; the mask broadcasts onto the
/// target and the target never expands.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MaskedFill {
    value: MaskedFillValue,
}

pub(super) const MASKED_FILL: OperationIdentity = OperationIdentity {
    name: "masked_fill",
    version: "1.0.0",
};

impl MaskedFill {
    #[inline]
    /// Captures an F32 fill scalar for checked conversion to the target dtype.
    pub const fn new(value: f32) -> Self {
        Self {
            value: MaskedFillValue::Float32(value.to_bits()),
        }
    }

    /// Masked assignment with a typed scalar converted to the target dtype.
    #[inline]
    pub fn typed(value: impl Into<MaskedFillValue>) -> Self {
        Self {
            value: value.into(),
        }
    }
}

impl Operation for MaskedFill {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = MaskedFillValue;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.value
    }

    fn infer(
        value: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        // Registration fixes two inputs on built-in dtypes and cpu.
        let (target, mask) = (&inputs[0], &inputs[1]);
        if mask.dtype != BOOL_DTYPE.identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "masked_fill_ requires a bool mask",
            ));
        }
        if !fits_target(mask.shape(), target.shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "masked_fill_ mask {:?} must broadcast to the target {:?}",
                    mask.shape(),
                    target.shape()
                ),
            ));
        }

        let kind = NumericKind::from_identity(target.dtype).expect("registered built-in dtype");
        value.encode(kind)?;
        Ok(InferredOutputs::one(TensorSpec::new(
            target.dtype,
            Layout::from_shape(target.shape(), kind.dtype().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(value: &Self::Attributes) -> Option<OperationKey> {
        let mut bytes = [0u8; 17];
        let (tag, bits) = match *value {
            MaskedFillValue::Float32(bits) => return Some(OperationKey::new(bits.to_le_bytes())),
            MaskedFillValue::Float64(bits) => (1, u128::from(bits)),
            MaskedFillValue::Signed(value) => (2, value as u128),
            MaskedFillValue::Unsigned(value) => (3, value),
            MaskedFillValue::Complex([real, imaginary]) => {
                (4, u128::from(real) | (u128::from(imaginary) << 64))
            }
        };

        bytes[0] = tag;
        bytes[1..].copy_from_slice(&bits.to_le_bytes());
        Some(OperationKey::new(bytes))
    }
}

impl Differentiation for MaskedFill {
    const SAVE: SaveRequirements = PAIR_SAVE;
    const EDGES: SaveSet = PAIR_EDGES;
    const REQUESTED: Option<RequestedDifferentiation<MaskedFillValue>> =
        Some(RequestedDifferentiation {
            save: index_save,
            vjp: fill_requested,
        });

    /// The target keeps the cotangent where the mask is false; the filled
    /// positions read the constant, so they get `+0`.
    fn vjp(
        _value: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = first_cotangent("masked_fill_", cotangents)?;
        let mask = saved_input(saved, "masked_fill_", (1, "mask is missing"))?.tensor()?;

        Ok(vec![
            seed.apply_inputs(MaskedFill::new(0.0), &[&mask])?,
            Tensor::zeros(&[])?,
        ])
    }
}

fn fill_requested(
    _: &MaskedFillValue,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let seed = first_cotangent("masked_fill_", request.cotangents())?;
    let mask = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| {
            crate::ops::shared::index_lines::missing_gradient("masked_fill_", "mask is missing")
        })?
        .tensor()?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: seed.apply_inputs(MaskedFill::new(0.0), &[&mask])?,
    }])
}

pub(crate) fn install_masked_fill(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<MaskedFill>(OperationSpec {
        identity: MASKED_FILL,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;
    kernels::cpu::install_kernel(builder)?;
    builder.register_differentiation::<MaskedFill>()
}

impl Tensor {
    /// Fill positions selected by a Bool mask in a fresh packed tensor.
    ///
    /// Both this tensor and `mask` broadcast to the output shape. The scalar
    /// converts to this tensor's dtype; gradients sum back to its original shape.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for incompatible shapes; [`ErrorKind::Dtype`] for a
    /// non-Bool mask or a scalar conversion overflow.
    pub fn masked_fill(
        &self,
        mask: &Tensor,
        value: impl Into<MaskedFillValue>,
    ) -> Result<Self, TensorError> {
        let layout = crate::ops::shared::broadcast::infer_broadcast(
            self.shape(),
            mask.shape(),
            self.dtype().element_stride(),
        )?;
        if layout.shape() == self.shape() {
            return self.apply_inputs(MaskedFill::typed(value), &[mask]);
        }
        self.expand(layout.shape())?
            .apply_inputs(MaskedFill::typed(value), &[mask])
    }

    /// Set the elements where `mask` is true to `value` (`Tensor.masked_fill_`
    /// with a scalar value).
    ///
    /// `mask` must be Bool and broadcast to this tensor's shape; the target
    /// never expands, so a larger mask is a shape error. An unselected NaN or
    /// infinity is copied unchanged. The write lands in a new packed buffer and
    /// this handle is rebound, so other views of the previous allocation keep
    /// their bytes (PyTorch writes through to the shared storage). A failed
    /// call leaves this handle, its aliases and its generation unchanged. The
    /// gradient to the target is the cotangent with the masked positions
    /// zeroed.
    ///
    /// All built-in value dtypes are accepted. The typed scalar converts to the
    /// target dtype without allocating a tensor; there is no value gradient.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for a non-Bool mask or a scalar conversion overflow.
    /// [`ErrorKind::Shape`] when the mask does not broadcast to the target.
    /// [`ErrorKind::Gradient`] for a requires-grad leaf while recording is on.
    /// A failure producing the mask propagates.
    pub fn masked_fill_(
        &mut self,
        mask: &Tensor,
        value: impl Into<MaskedFillValue>,
    ) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        let result = self.apply_inputs(MaskedFill::typed(value), &[mask])?;
        self.commit_snapshot("masked_fill_", result)
    }
}
