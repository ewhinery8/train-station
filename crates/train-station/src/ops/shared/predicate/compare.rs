//! Inference, dtype domain and kernel eligibility of the six comparisons (`eq` to `ge`): F32,
//! F64, every integer and the two half dtypes, Bool out; `eq` and `ne` also take the two complex
//! dtypes. Two operands of one half dtype are accepted through [`infer_compare_with_half`].

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::KernelSignature;
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::broadcast::{broadcast_output_equals, infer_broadcast};
use crate::ops::shared::complex;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::lane_ops::LaneElement;
use crate::runtime::CPU_DEVICE;

/// F32, F64, Bool, every integer and the two half dtypes: the dtypes of the six comparisons.
pub(crate) const HALF_COMPARE_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    crate::dtype::F64_DTYPE.identity(),
    crate::dtype::BOOL_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::U16_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::U32_DTYPE.identity(),
    crate::dtype::U64_DTYPE.identity(),
    crate::dtype::I128_DTYPE.identity(),
    crate::dtype::U128_DTYPE.identity(),
    crate::dtype::F16_DTYPE.identity(),
    crate::dtype::BF16_DTYPE.identity(),
];

/// The dtypes of `eq` and `ne`: those of the six comparisons and the two complex dtypes.
pub(crate) const EQUALITY_DTYPES: &[DtypeIdentity] = &{
    let mut dtypes = [F32_DTYPE.identity(); HALF_COMPARE_DTYPES.len() + 2];
    let mut index = 0;
    while index < HALF_COMPARE_DTYPES.len() {
        dtypes[index] = HALF_COMPARE_DTYPES[index];
        index += 1;
    }
    dtypes[index] = C64_DTYPE.identity();
    dtypes[index + 1] = C128_DTYPE.identity();
    dtypes
};

/// Inferred Bool output of a comparison: two F32 operands, or two operands of one F64, integer,
/// Bool, F16 or Bf16 dtype.
pub(crate) fn infer_compare_with_half(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_compare::<false>(inputs)
}

/// Inferred Bool output of `eq` or `ne`: [`infer_compare_with_half`] and two complex operands of
/// one dtype.
pub(crate) fn infer_equality(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_compare::<true>(inputs)
}

/// The shared inference; `COMPLEX` admits two complex operands of one dtype.
fn infer_compare<const COMPLEX: bool>(
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "compare requires two inputs",
        ));
    };
    if left.dtype != F32_DTYPE.identity() || right.dtype != F32_DTYPE.identity() {
        return infer_wide_compare::<COMPLEX>([left, right]);
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "compare requires cpu"));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), BOOL_DTYPE.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Inferred Bool output of a comparison of two operands of one F64, integer, Bool, half or (when
/// `COMPLEX`) complex dtype.
#[cold]
#[inline(never)]
fn infer_wide_compare<const COMPLEX: bool>(
    operands: [&TensorSpec<&Layout>; 2],
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = operands;
    let is_half = left.dtype == F16_DTYPE.identity() || left.dtype == BF16_DTYPE.identity();
    let is_complex = COMPLEX && complex::dtype(left.dtype).is_some();

    if left.dtype != right.dtype
        || (left.dtype != F64_DTYPE.identity()
            && IntLane::of(left.dtype).is_none()
            && !is_half
            && !is_complex)
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "compare requires two operands of one f32, f64, integer, f16 or bf16 dtype (eq and ne also complex)",
        ));
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "compare requires cpu"));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), BOOL_DTYPE.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        BOOL_DTYPE.identity(),
        layout,
        CPU_DEVICE,
    )))
}

pub(crate) fn supports_compare(signature: KernelSignature<'_>) -> bool {
    supports_compare_of::<f32>(signature)
}

/// Comparison eligibility for the element type `E`: both operands are `E` on the CPU, the
/// output is a packed fresh Bool buffer, and the inputs broadcast to it.
pub(crate) fn supports_compare_of<E: LaneElement>(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 2
        && outputs.len() == 1
        && inputs
            .iter()
            .all(|spec| spec.dtype == E::descriptor().identity() && spec.device == CPU_DEVICE)
        && outputs[0].dtype == BOOL_DTYPE.identity()
        && outputs[0].device == CPU_DEVICE
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && outputs[0].layout.element_stride() == BOOL_DTYPE.element_stride()
        && broadcast_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}
