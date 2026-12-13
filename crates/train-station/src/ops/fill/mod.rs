//! Typed snapshot fill (`torch.Tensor.fill_` / `fill_.Scalar`).

mod scalar;
#[cfg(test)]
mod tests;

pub use scalar::FillScalar;

use crate::dtype::{F32_DTYPE, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{Kernel, KernelCall, KernelOutcome, KernelSignature};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::{
    shared::drivers::register::{PrioritySlot, register_cpu_kernel},
    shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES},
};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Out-of-place fill of every logical element with one scalar (`torch.Tensor.fill_` without the
/// mutation). The result is packed contiguous.
///
/// [`Tensor::fill_`] applies it and writes the result into `self`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Fill {
    value: FillScalar,
}

/// CPU scalar kernel for [`Fill`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FillCpuScalarKernel;

const FILL: OperationIdentity = OperationIdentity {
    name: "fill",
    version: "1.0.0",
};

impl Fill {
    #[inline]
    /// Fills with an F32 value, converted to the destination dtype.
    pub const fn new(value: f32) -> Self {
        Self {
            value: FillScalar::from_f32(value),
        }
    }

    #[inline]
    /// The fill value converted to F32; other scalar kinds may lose precision.
    pub const fn value(self) -> f32 {
        self.value.as_f32()
    }

    /// Fills with `value`, keeping its integer, floating or complex kind and precision.
    #[inline]
    pub fn with_value(value: impl Into<FillScalar>) -> Self {
        Self {
            value: value.into(),
        }
    }
}

impl Operation for Fill {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = FillScalar;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.value
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [input] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "fill requires one input",
            ));
        };

        let kind = NumericKind::from_identity(input.dtype)
            .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "fill requires a built-in dtype"))?;
        attributes.encode(kind.dtype())?;
        if input.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "fill requires cpu"));
        }

        let layout = Layout::from_shape(input.shape(), kind.dtype().element_stride())?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(attributes.key())
    }
}

impl Differentiation for Fill {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<FillScalar>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: |_, _, _| crate::gradtrack::SaveKind::None,
            vjp: |_, request| {
                if request.demand().is_empty() {
                    return Ok(Vec::new());
                }
                Ok(vec![crate::gradtrack::InputGradient {
                    input_ordinal: 0,
                    gradient: zero_cotangent(request.cotangents())?,
                }])
            },
        });

    fn vjp(
        _attributes: &Self::Attributes,
        _saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        Ok(vec![zero_cotangent(cotangents)?])
    }
}

fn zero_cotangent(cotangents: &[Tensor]) -> Result<Tensor, TensorError> {
    let seed = &cotangents[0];
    Tensor::zeros_for(seed.shape(), seed.dtype())
}

// SAFETY: built-in CPU dtypes only; supports admits one input and a packed same-shape output;
// the kernel writes `value` to every logical element and does not read inputs;
// empty layouts write nothing.
unsafe impl Kernel for FillCpuScalarKernel {
    type Attributes = FillScalar;

    fn supports(&self, _attributes: &FillScalar, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && outputs.len() == 1
            && inputs
                .iter()
                .chain(outputs.iter())
                .all(|spec| spec.dtype == inputs[0].dtype && spec.device == CPU_DEVICE)
            && NumericKind::from_identity(inputs[0].dtype).is_some()
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && outputs[0].layout.element_stride()
                == NumericKind::from_identity(outputs[0].dtype)
                    .unwrap()
                    .dtype()
                    .element_stride()
            && inputs[0].shape() == outputs[0].shape()
    }

    fn run(
        &self,
        attributes: &FillScalar,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let output = &mut call.outputs()[0];
        let layout = output.spec().layout;

        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        let numel = layout.numel();

        if numel != 0 {
            let stride = layout.element_stride();
            let ptr = output.as_mut_ptr();
            let kind = NumericKind::from_identity(output.spec().dtype).unwrap();
            let encoding = attributes
                .encode(kind.dtype())
                .expect("inferred fill scalar");

            // Keep the incumbent F32 store loop and its exact scalar bits.
            if kind.dtype() == &F32_DTYPE {
                let value = f32::from_ne_bytes(encoding[..4].try_into().unwrap());
                for index in 0..numel {
                    // SAFETY: exclusive packed output, every offset is in span.
                    unsafe { ptr.add(index * stride).cast::<f32>().write(value) };
                }
                return Ok(KernelOutcome::Ready);
            }

            for index in 0..numel {
                // SAFETY: exclusive packed output; `index * stride` is an
                // in-span element start; the kernel does not read the input.
                unsafe {
                    ptr.add(index * stride)
                        .copy_from_nonoverlapping(encoding.as_ptr(), kind.dtype().width());
                }
            }
        }
        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install_fill(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Fill>(OperationSpec {
        identity: FILL,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        FILL,
        ("fill_cpu_scalar", "1.0.0"),
        (None, PrioritySlot::F32),
        FillCpuScalarKernel,
    )?;

    builder.register_differentiation::<Fill>()
}

impl Tensor {
    /// Sets every element of `self` to `value` (`torch.Tensor.fill_`).
    ///
    /// `self`'s layout may become contiguous.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if `value` cannot be converted to `self`'s dtype or the dtype is not
    /// supported. [`ErrorKind::Device`] for an unsupported device. [`ErrorKind::Gradient`] if
    /// `self` is a requires-grad leaf while gradient recording is on. A failed call leaves `self`
    /// unchanged.
    pub fn fill_(&mut self, value: impl Into<FillScalar>) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        if self.track().is_none() && self.value().is_uninitialized() {
            let result = self.full_like(value)?;
            return self.commit_snapshot("fill_", result);
        }

        let result = self.apply(Fill::with_value(value))?;
        self.commit_snapshot("fill_", result)
    }
}
