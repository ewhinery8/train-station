//! Shared inference, kernel eligibility, and catalog install for Bool predicates.

use crate::dtype::{BOOL_DTYPE, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{Kernel, KernelSignature};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, OperationDomain,
    OperationIdentity, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::shared::broadcast::{broadcast_output_equals, infer_broadcast};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::lane_ops::LaneElement;
use crate::runtime::{CPU_DEVICE, DeviceIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

pub(crate) use self::compare::{
    EQUALITY_DTYPES, HALF_COMPARE_DTYPES, infer_compare_with_half, infer_equality,
    supports_compare, supports_compare_of,
};
pub(crate) use self::dtypes::{
    ARITHMETIC_BOOL_INT_DTYPES, ARITHMETIC_DTYPES, CLASS_DTYPES, F32_DTYPES, NUMERIC_DTYPES,
    REAL_FLOAT_ALL_INT_DTYPES, REAL_FLOAT_BOOL_INT_DTYPES, REAL_FLOAT_COMPLEX_DTYPES,
    REAL_FLOAT_DTYPES, REAL_FLOAT_SIGNED_INT_COMPLEX_DTYPES, REAL_FLOAT_SIGNED_INT_DTYPES,
};
pub(super) mod compare;
pub(super) mod dtypes;
pub(crate) const CPU_DEVICES: &[DeviceIdentity] = &[CPU_DEVICE];

pub(crate) const COMPARE_SAVE: SaveRequirements =
    SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
pub(crate) const COMPARE_EDGES: SaveSet = SaveSet::none(2);
pub(crate) const UNARY_SAVE: SaveRequirements =
    SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
pub(crate) const UNARY_EDGES: SaveSet = SaveSet::none(1);
/// Two inputs: input 0 is the only edge and input 1 (an index or mask) is saved as data with no
/// gradient (`gather`, `index_select`, `masked_fill`, `masked_select`).
pub(crate) const PAIR_EDGES: SaveSet = SaveSet::from_bits(2, 0b01);
pub(crate) const PAIR_SAVE: SaveRequirements =
    SaveRequirements::new(SaveSet::from_bits(2, 0b10), SaveSet::none(1));
/// Three inputs: inputs 0 and 2 are edges and input 1 (an index, mask or condition) is saved as
/// data with no gradient (`scatter`, `scatter_add`, `masked_scatter`, `where_cond`).
pub(crate) const TRIPLE_EDGES: SaveSet = SaveSet::from_bits(3, 0b101);
pub(crate) const TRIPLE_SAVE: SaveRequirements =
    SaveRequirements::new(SaveSet::from_bits(3, 0b010), SaveSet::none(1));

pub(crate) fn infer_logical_binary(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "logical requires two inputs",
        ));
    };

    if left.dtype != BOOL_DTYPE.identity() || right.dtype != BOOL_DTYPE.identity() {
        return Err(TensorError::new(ErrorKind::Dtype, "logical requires bool"));
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "logical requires cpu"));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), BOOL_DTYPE.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

pub(crate) fn infer_logical_not(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "logical_not requires one input",
        ));
    };

    if input.dtype != BOOL_DTYPE.identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "logical_not requires bool",
        ));
    }
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "logical_not requires cpu",
        ));
    }

    let layout = Layout::from_shape(input.shape(), BOOL_DTYPE.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Binary elementwise eligibility for the element type `E`: every operand and the
/// output are `E` on the CPU, the output is a packed fresh buffer, and the inputs broadcast to it.
pub(crate) fn supports_binary<E: LaneElement>(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let dtype = E::descriptor();
    inputs.len() == 2
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == dtype.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == dtype.element_stride()
        && broadcast_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}

/// Unary elementwise eligibility for the element type `E`.
pub(crate) fn supports_unary<E: LaneElement>(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let dtype = E::descriptor();
    inputs.len() == 1
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == dtype.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == dtype.element_stride()
        && inputs[0].shape() == outputs[0].shape()
}

pub(crate) fn supports_binary_f32(signature: KernelSignature<'_>) -> bool {
    supports_binary::<f32>(signature)
}

pub(crate) fn supports_unary_f32(signature: KernelSignature<'_>) -> bool {
    supports_unary::<f32>(signature)
}

pub(crate) fn supports_unary_f64(signature: KernelSignature<'_>) -> bool {
    supports_unary::<f64>(signature)
}

/// F32, F16 or BF16: the kernels whose body runs on F32 lanes.
pub(crate) fn supports_unary_half(signature: KernelSignature<'_>) -> bool {
    supports_unary::<f32>(signature)
        || supports_unary::<crate::dtype::F16>(signature)
        || supports_unary::<crate::dtype::Bf16>(signature)
}

pub(crate) fn infer_classify(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "classification requires one input",
        ));
    };

    let dtype = input.dtype;
    if dtype != F32_DTYPE.identity()
        && IntLane::of(dtype).is_none()
        && !super::wide_class::is_real_wide(dtype)
        && super::complex::dtype(dtype).is_none()
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "classification requires a float, complex, bool, or integer dtype",
        ));
    }
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "classification requires cpu",
        ));
    }

    let layout = Layout::from_shape(input.shape(), BOOL_DTYPE.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

pub(crate) fn supports_classify(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let Some(input) = inputs.first() else {
        return false;
    };
    let dtype = input.dtype;
    inputs.len() == 1
        && outputs.len() == 1
        && (dtype == F32_DTYPE.identity() || IntLane::of(dtype).is_some())
        && input.device == CPU_DEVICE
        && outputs[0].dtype == BOOL_DTYPE.identity()
        && outputs[0].device == CPU_DEVICE
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == BOOL_DTYPE.element_stride()
        && input.shape() == outputs[0].shape()
}

pub(crate) fn supports_logical_binary(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 2
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == BOOL_DTYPE.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == BOOL_DTYPE.element_stride()
        && broadcast_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}

pub(crate) fn supports_logical_not(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 1
        && outputs.len() == 1
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == BOOL_DTYPE.identity() && spec.device == CPU_DEVICE)
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == BOOL_DTYPE.element_stride()
        && inputs[0].layout.numel() == outputs[0].layout.numel()
        && inputs[0].shape() == outputs[0].shape()
}

pub(crate) fn detached_vjp(
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let _ = (saved, cotangents);
    Ok(Vec::new())
}

pub(crate) struct PredicateInstall<K> {
    pub identity: OperationIdentity,
    pub dtypes: DtypeDomain,
    pub input_arity: Arity,
    pub scalar_name: &'static str,
    pub scalar: K,
    pub simd: fn(&mut RuntimeBuilder) -> Result<(), TensorError>,
}

pub(crate) fn install_predicate<O, K>(
    builder: &mut RuntimeBuilder,
    body: PredicateInstall<K>,
) -> Result<(), TensorError>
where
    O: crate::gradtrack::Differentiation<Attributes = ()>,
    K: Kernel<Attributes = ()>,
{
    builder.register_operation::<O>(OperationSpec {
        identity: body.identity,
        domain: OperationDomain {
            dtypes: body.dtypes,
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: body.input_arity,
        aliases: &[OutputAlias::Fresh],
    })?;

    // Scalar + ISA kernels are registered together by the elementwise helper.
    let _ = body.scalar;
    let _ = body.scalar_name;
    (body.simd)(builder)?;
    builder.register_differentiation::<O>()
}

#[inline]
pub(crate) fn unit_attrs() -> &'static () {
    static UNIT: () = ();
    &UNIT
}
