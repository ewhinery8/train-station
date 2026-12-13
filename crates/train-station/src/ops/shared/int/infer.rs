//! Shape and dtype inference of the operations that run on integers only (or, for
//! `fmod`, `div_trunc` and `div`, on integers beside their float forms).

use super::dispatch::IntLane;
use super::engine::OutputKind;
use crate::dtype::{BF16_DTYPE, BOOL_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::broadcast::infer_broadcast;
use crate::runtime::CPU_DEVICE;

/// How the second operand of a binary integer operation relates to the first.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Operands {
    /// Both operands have one dtype.
    Pair,
}

/// Inferred output of a broadcasting binary operation over integer or Bool operands.
///
/// The output is the operand dtype ([`OutputKind::Input`], so a Bool stays a Bool), a Bool
/// byte or `f32`.
#[cold]
#[inline(never)]
pub(crate) fn infer_integer_pair(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
    rule: (Operands, OutputKind),
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires two inputs"),
        ));
    };
    let Some(lane) = IntLane::of(left.dtype) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires integer operands"),
        ));
    };
    let (Operands::Pair, output) = rule;
    if right.dtype != left.dtype {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires operands of one integer dtype"),
        ));
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    let dtype = output_dtype(output, left.dtype, lane);
    let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Inferred output of a broadcasting binary operation over two `F32`, two `F64` or two
/// operands of one integer dtype (`div_trunc` and `fmod`; the output has the operand dtype).
///
/// A mixed pair never reaches inference: promotion has converted it to the common dtype.
// Out of line: `div_trunc`'s half-aware wrapper would otherwise absorb this body into
// `apply_operation`, growing the F32, F64 and integer call path by hundreds of instructions.
#[inline(never)]
pub(crate) fn infer_float_or_integer_pair(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
    rule: (Operands, OutputKind),
) -> Result<InferredOutputs, TensorError> {
    let [left, right] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires two inputs"),
        ));
    };
    let Some(dtype) = [&F32_DTYPE, &F64_DTYPE]
        .into_iter()
        .find(|dtype| dtype.identity() == left.dtype)
    else {
        return infer_integer_pair(name, inputs, rule);
    };
    if right.dtype != left.dtype {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires operands of one dtype"),
        ));
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// [`infer_float_or_integer_pair`], and two `F16` or two `Bf16` operands (`div_trunc` only; the
/// output has the operand dtype). `fmod` keeps the narrower inference.
pub(crate) fn infer_half_float_or_integer_pair(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
    rule: (Operands, OutputKind),
) -> Result<InferredOutputs, TensorError> {
    match inputs {
        [left, right]
            if left.dtype == F16_DTYPE.identity() || left.dtype == BF16_DTYPE.identity() =>
        {
            infer_half_pair(name, (left, right))
        }
        _ => infer_float_or_integer_pair(name, inputs, rule),
    }
}

/// The half case of [`infer_half_float_or_integer_pair`], out of line so the F32, F64 and integer
/// calls that share the operation pay only the dtype test.
#[inline(never)]
fn infer_half_pair(
    name: &'static str,
    (left, right): (&TensorSpec<&Layout>, &TensorSpec<&Layout>),
) -> Result<InferredOutputs, TensorError> {
    let dtype = if left.dtype == F16_DTYPE.identity() {
        &F16_DTYPE
    } else {
        &BF16_DTYPE
    };

    if right.dtype != left.dtype {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires operands of one dtype"),
        ));
    }
    if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    let layout = infer_broadcast(left.shape(), right.shape(), dtype.element_stride())?;

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Inferred output of a unary operation over an integer or Bool operand: same shape and dtype.
pub(crate) fn infer_integer_unary(
    name: &'static str,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one input"),
        ));
    };
    let Some(lane) = IntLane::of(input.dtype) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires an integer operand"),
        ));
    };
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    let dtype = output_dtype(OutputKind::Input, input.dtype, lane);

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        Layout::from_shape(input.shape(), dtype.element_stride())?,
        CPU_DEVICE,
    )))
}

pub(crate) fn output_dtype(
    output: OutputKind,
    input: crate::dtype::DtypeIdentity,
    lane: IntLane,
) -> &'static crate::dtype::Dtype {
    match output {
        OutputKind::Input if input == BOOL_DTYPE.identity() => &BOOL_DTYPE,
        OutputKind::Input => lane.dtype(),
        OutputKind::Bool => &BOOL_DTYPE,
        OutputKind::F32 => &F32_DTYPE,
    }
}
