//! Numpy-style broadcast shape inference.

use crate::dtype::{BF16_DTYPE, BOOL_DTYPE, Dtype, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
pub(crate) use crate::operation::shape::broadcast_dim;
use crate::operation::shape::fill_broadcast_shapes;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::runtime::{CPU_DEVICE, DeviceIdentity, DeviceLabel};

use super::INLINE_RANK;
use super::int::dispatch::IntLane;
use super::int::engine::OutputKind;
use super::int::infer::{Operands, infer_integer_pair};

/// The floating dtype both operands of a binary arithmetic op share.
///
/// Mixed dtypes reach `infer` only if promotion is not installed for the pair.
#[inline]
pub(crate) fn shared_float_dtype(
    name: &'static str,
    operands: [&TensorSpec<&Layout>; 2],
) -> Result<&'static Dtype, TensorError> {
    let [left, right] = operands;
    let dtype = if left.dtype == F32_DTYPE.identity() {
        &F32_DTYPE
    } else if left.dtype == F64_DTYPE.identity() {
        &F64_DTYPE
    } else if left.dtype == F16_DTYPE.identity() {
        &F16_DTYPE
    } else if left.dtype == BF16_DTYPE.identity() {
        &BF16_DTYPE
    } else if let Some(dtype) = super::complex::dtype(left.dtype) {
        dtype
    } else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{name}(): dtypes {} and {} require a supported floating dtype",
                left.dtype.name, right.dtype.name
            ),
        ));
    };

    if !right.dtype.same_as(left.dtype) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{name}(): dtypes {} and {} require operands of one dtype",
                left.dtype.name, right.dtype.name
            ),
        ));
    }
    Ok(dtype)
}

/// Floating binary inference for ops that device providers may implement (Add, Mul): both
/// operands must share a device context, and the output stays there. Whether a kernel exists
/// for that device is decided at selection, not here.
#[inline]
pub(crate) fn infer_device_binary(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_binary::<false, true, false>(name, inputs)
}

/// As [`infer_device_binary`] on the CPU only, and integer operands of one dtype give `f32`
/// (true division).
#[inline(always)]
pub(crate) fn infer_true_divide(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_binary::<true, false, false>(name, inputs)
}

fn infer_binary<const TRUE_DIVIDE: bool, const SAME_DEVICE: bool, const DIFFERENCE: bool>(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires two inputs"),
        ));
    };
    let dtype = if left.dtype == F32_DTYPE.identity() {
        &F32_DTYPE
    } else if left.dtype == F64_DTYPE.identity() {
        &F64_DTYPE
    } else if left.dtype == F16_DTYPE.identity() {
        &F16_DTYPE
    } else if left.dtype == BF16_DTYPE.identity() {
        &BF16_DTYPE
    } else if let Some(dtype) = super::complex::dtype(left.dtype) {
        dtype
    } else if TRUE_DIVIDE {
        return infer_integer_pair(name, inputs, (Operands::Pair, OutputKind::F32));
    } else {
        return infer_integer_binary(name, [left, right], DIFFERENCE);
    };
    if !right.dtype.same_as(left.dtype) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{name}(): dtypes {} and {} require operands of one dtype",
                left.dtype.name, right.dtype.name
            ),
        ));
    }
    if left.device != right.device || (!SAME_DEVICE && left.device != CPU_DEVICE) {
        return Err(TensorError::new(
            ErrorKind::Device,
            if SAME_DEVICE {
                let shown = [left.device, right.device];
                format!(
                    "{name}(): devices {} and {} require operands in the same device context",
                    DeviceLabel::new(left.device, &shown),
                    DeviceLabel::new(right.device, &shown)
                )
            } else {
                cpu_only_message(name, &[left.device, right.device])
            },
        ));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        left.device,
    )))
}

/// CPU binary inference for `sub`: two Bool operands are a `Dtype` error, as in PyTorch
/// (`sub_check`), where `Bool - Bool` has no meaning (use `bitwise_xor` or `logical_xor`).
#[inline(always)]
pub(crate) fn infer_difference(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    infer_binary::<false, false, true>(name, inputs)
}

/// Inferred output of a broadcasting binary arithmetic op over one integer dtype. Bool
/// operands stay Bool (a byte of 0 or 1), as in PyTorch: `add` is the logical or and `mul` the
/// logical and. A `difference` of two Bools is rejected.
#[cold]
#[inline(never)]
fn infer_integer_binary(
    name: &'static str,
    operands: [&TensorSpec<&Layout>; 2],
    difference: bool,
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = operands;
    let Some(lane) = IntLane::of(left.dtype) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires a numeric dtype"),
        ));
    };

    if !right.dtype.same_as(left.dtype) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!(
                "{name}(): dtypes {} and {} require operands of one dtype",
                left.dtype.name, right.dtype.name
            ),
        ));
    }

    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            cpu_only_message(name, &[left.device, right.device]),
        ));
    }

    let dtype = if left.dtype == BOOL_DTYPE.identity() {
        if difference {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                format!("{name} of two bool operands is not supported; use bitwise_xor"),
            ));
        }
        &BOOL_DTYPE
    } else {
        lane.dtype()
    };

    let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// The F32, F64, F16 or BF16 descriptor of `identity`; `None` for every other dtype.
pub(crate) fn real_float_dtype(identity: DtypeIdentity) -> Option<&'static Dtype> {
    if identity == F32_DTYPE.identity() {
        Some(&F32_DTYPE)
    } else if identity == F64_DTYPE.identity() {
        Some(&F64_DTYPE)
    } else if identity == F16_DTYPE.identity() {
        Some(&F16_DTYPE)
    } else if identity == BF16_DTYPE.identity() {
        Some(&BF16_DTYPE)
    } else {
        None
    }
}

/// Inferred output of a unary elementwise op over a real or complex float: same shape, same dtype.
pub(crate) fn infer_float_unary(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one input"),
        ));
    };
    let dtype = if let Some(dtype) = real_float_dtype(input.dtype) {
        dtype
    } else if let Some(dtype) = super::complex::dtype(input.dtype) {
        dtype
    } else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires a supported floating dtype"),
        ));
    };

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            cpu_only_message(name, &[input.device]),
        ));
    }

    let layout = Layout::from_shape(input.shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Refusal of operands outside the built-in CPU device, naming each operand's device.
#[cold]
fn cpu_only_message(name: &str, devices: &[DeviceIdentity]) -> String {
    let mut shown = devices.to_vec();
    shown.push(CPU_DEVICE);
    let labels: Vec<String> = devices
        .iter()
        .map(|device| DeviceLabel::new(*device, &shown).to_string())
        .collect();

    format!(
        "{name}(): operands on {}; this operation runs only on {}",
        labels.join(" and "),
        DeviceLabel::new(CPU_DEVICE, &shown),
    )
}

/// Packed output layout for two numpy-style broadcastable shapes.
pub(crate) fn infer_broadcast(
    left: &[usize],
    right: &[usize],
    element_stride: usize,
) -> Result<Layout, TensorError> {
    let rank = left.len().max(right.len());
    if rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        fill_broadcast_shapes(&[left, right], &mut shape[..rank])?;
        Layout::from_shape(&shape[..rank], element_stride)
    } else {
        let mut shape = vec![0usize; rank];
        fill_broadcast_shapes(&[left, right], &mut shape)?;
        Layout::from_shape(&shape, element_stride)
    }
}

pub(crate) fn broadcast_output_equals(left: &[usize], right: &[usize], out: &[usize]) -> bool {
    if out.len() != left.len().max(right.len()) {
        return false;
    }

    let rank = out.len();
    (0..rank).all(|index| {
        broadcast_dim(
            dim_or_one(left, rank, index),
            dim_or_one(right, rank, index),
        )
        .is_ok_and(|size| size == out[index])
    })
}

#[inline]
fn dim_or_one(shape: &[usize], out_rank: usize, index: usize) -> usize {
    let leading = out_rank - shape.len();
    if index < leading {
        1
    } else {
        shape[index - leading]
    }
}

/// Resolve all three shapes before checking the final packed storage geometry.
pub(crate) fn infer_broadcast3(
    shapes: (&[usize], &[usize], &[usize]),
    element_stride: usize,
) -> Result<Layout, TensorError> {
    let (first, second, third) = shapes;
    let rank = first.len().max(second.len()).max(third.len());

    if rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        fill_broadcast_shapes(&[first, second, third], &mut shape[..rank])?;
        Layout::from_shape(&shape[..rank], element_stride)
    } else {
        let mut shape = vec![0usize; rank];
        fill_broadcast_shapes(&[first, second, third], &mut shape)?;
        Layout::from_shape(&shape, element_stride)
    }
}

#[cfg(test)]
mod tests;
