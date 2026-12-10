//! Registration of the single-input reduction operations on the CPU device.

use crate::dtype::{Dtype, DtypeIdentity, F32_DTYPE, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SavedValue};
use crate::kernel::Kernel;
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr};
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::ops::shared::reduction::Reduction;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// Registers the reduction `O` over `dtypes` on the CPU, its four kernels under `names`, and its
/// differentiation.
///
/// Every reduction is pure, takes one input, produces a fresh output of any rank and is total over
/// element content; only the dtype list, the kernel names and the kernels differ per operation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn install_reduction<O: Operation + Differentiation>(
    builder: &mut RuntimeBuilder,
    identity: OperationIdentity,
    dtypes: &'static [DtypeIdentity],
    names: UnaryAttrNames,
    kernels: (
        impl Kernel<Attributes = O::Attributes>,
        impl Kernel<Attributes = O::Attributes>,
        impl Kernel<Attributes = O::Attributes>,
        impl Kernel<Attributes = O::Attributes>,
    ),
) -> Result<(), TensorError> {
    builder.register_operation::<O>(OperationSpec {
        identity,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(dtypes),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;
    register_unary_attr(builder, identity, names, kernels)?;
    builder.register_differentiation::<O>()
}

/// The one input of a reduction, or [`ErrorKind::Shape`] naming `name` when the arity is not one.
pub(crate) fn single_input<'a>(
    inputs: &'a [TensorSpec<&'a Layout>],
    name: &str,
) -> Result<&'a TensorSpec<&'a Layout>, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one input"),
        ));
    };
    Ok(input)
}

/// [`ErrorKind::Dtype`] naming `name` unless `input` is F32.
pub(crate) fn require_f32(input: &TensorSpec<&Layout>, name: &str) -> Result<(), TensorError> {
    if input.dtype != F32_DTYPE.identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires f32"),
        ));
    }
    Ok(())
}

/// [`ErrorKind::Device`] naming `name` unless `input` is on the CPU.
pub(crate) fn require_cpu(input: &TensorSpec<&Layout>, name: &str) -> Result<(), TensorError> {
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }
    Ok(())
}

/// The one F32 CPU input of a reduction, checked in the order arity, dtype, device.
pub(crate) fn single_f32_cpu_input<'a>(
    inputs: &'a [TensorSpec<&'a Layout>],
    name: &str,
) -> Result<&'a TensorSpec<&'a Layout>, TensorError> {
    let input = single_input(inputs, name)?;
    require_f32(input, name)?;
    require_cpu(input, name)?;
    Ok(input)
}

/// The inferred single CPU output of `dtype` with the reduced shape of `plan`.
pub(crate) fn reduced_output(
    plan: &Reduction,
    dtype: &Dtype,
) -> Result<InferredOutputs, TensorError> {
    let layout = Layout::from_shape(plan.output_shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// The first cotangent of a reduction, or [`ErrorKind::Gradient`] naming `name` when none arrived.
pub(crate) fn first_cotangent<'a>(
    cotangents: &'a [Tensor],
    name: &str,
) -> Result<&'a Tensor, TensorError> {
    cotangents.first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, format!("{name} cotangent is missing"))
    })
}

/// The dtype `saved` was recorded with.
pub(crate) fn saved_dtype(saved: &SavedValue) -> &'static Dtype {
    NumericKind::from_identity(saved.dtype())
        .expect("built-in reduction dtype")
        .dtype()
}

/// `gradient` cast back to the dtype of the saved reduction input.
pub(crate) fn restore_saved_dtype(
    gradient: Tensor,
    saved: &SavedValue,
) -> Result<Tensor, TensorError> {
    gradient.cast(saved_dtype(saved))
}
