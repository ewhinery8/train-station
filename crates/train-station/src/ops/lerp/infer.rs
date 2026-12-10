//! Dtype and broadcast layout of `lerp`.
//!
//! `start` and `end` must share a floating or complex dtype. A rank-zero tensor weight promotes
//! with that dtype; any other tensor weight must match it. A scalar weight keeps the tensor dtype,
//! except a complex scalar, which promotes a real float to the matching complex width. Integer and
//! Bool tensors are outside the kernel domain.

use crate::dtype::{NumericKind, promote};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::broadcast::{infer_broadcast, infer_broadcast3};
use crate::runtime::CPU_DEVICE;

use super::scalar::{LerpScalar, LerpWeight};

/// Output kind of the admitted inputs.
pub(super) fn from_specs(
    inputs: &[TensorSpec<&Layout>],
    weight: LerpWeight,
) -> Result<NumericKind, TensorError> {
    let start = operand(
        inputs
            .first()
            .ok_or_else(|| error(ErrorKind::Shape, "lerp requires two or three inputs"))?,
    )?;
    let end = operand(
        inputs
            .get(1)
            .ok_or_else(|| error(ErrorKind::Shape, "lerp requires two or three inputs"))?,
    )?;

    let weight_tensor = match weight {
        LerpWeight::Scalar(_) => {
            if inputs.len() != 2 {
                return Err(error(
                    ErrorKind::Shape,
                    "lerp scalar weight takes start and end",
                ));
            }
            None
        }
        LerpWeight::Tensor => {
            let third = inputs.get(2).ok_or_else(|| {
                error(
                    ErrorKind::Shape,
                    "lerp tensor weight takes start, end and weight",
                )
            })?;

            if inputs.len() != 3 {
                return Err(error(
                    ErrorKind::Shape,
                    "lerp tensor weight takes start, end and weight",
                ));
            }

            Some(operand(third)?.0)
        }
    };

    forward_kind(
        start.0,
        end.0,
        weight,
        weight_tensor.map(|kind| (kind, inputs[2].rank() == 0)),
    )
}

/// Output kind from operand kinds. `weight_tensor` is `(kind, rank_zero)` for a tensor weight.
#[allow(
    clippy::too_many_arguments,
    reason = "the output kind needs start, end, the weight and the tensor weight's kind"
)]
pub(super) fn forward_kind(
    start: NumericKind,
    end: NumericKind,
    weight: LerpWeight,
    weight_tensor: Option<(NumericKind, bool)>,
) -> Result<NumericKind, TensorError> {
    if !is_lerp_dtype(start) || !is_lerp_dtype(end) {
        return Err(error(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        ));
    }
    if start != end {
        return Err(error(ErrorKind::Dtype, "lerp end dtype must match start"));
    }

    match weight {
        LerpWeight::Scalar(value) => apply_scalar(start, value),
        LerpWeight::Tensor => {
            let (kind, rank_zero) = weight_tensor.ok_or_else(|| {
                error(
                    ErrorKind::Shape,
                    "lerp tensor weight takes start, end and weight",
                )
            })?;

            if !is_lerp_dtype(kind) {
                return Err(error(
                    ErrorKind::Dtype,
                    "lerp requires a floating or complex dtype",
                ));
            }

            if rank_zero {
                promote(start, kind).ok_or_else(|| {
                    error(
                        ErrorKind::Dtype,
                        "lerp weight has no common dtype with start",
                    )
                })
            } else if kind != start {
                Err(error(
                    ErrorKind::Dtype,
                    "lerp weight dtype must match start",
                ))
            } else {
                Ok(start)
            }
        }
    }
}

/// Contiguous output layout. The element stride is the result dtype's width.
pub(super) fn output_layout(
    shapes: (&[usize], &[usize], Option<&[usize]>),
    kind: NumericKind,
) -> Result<Layout, TensorError> {
    let stride = kind.dtype().element_stride();
    match shapes.2 {
        None => infer_broadcast(shapes.0, shapes.1, stride),
        Some(weight) => infer_broadcast3((shapes.0, shapes.1, weight), stride),
    }
}

fn apply_scalar(kind: NumericKind, value: LerpScalar) -> Result<NumericKind, TensorError> {
    match value {
        LerpScalar::Complex(_, _) => match kind {
            NumericKind::F64 | NumericKind::C128 => Ok(NumericKind::C128),
            NumericKind::F32 | NumericKind::F16 | NumericKind::Bf16 | NumericKind::C64 => {
                Ok(NumericKind::C64)
            }
            _ => Err(error(
                ErrorKind::Dtype,
                "lerp complex weight requires a floating tensor",
            )),
        },
        LerpScalar::Int(_) | LerpScalar::Float(_) => Ok(kind),
    }
}

fn operand(spec: &TensorSpec<&Layout>) -> Result<(NumericKind, bool), TensorError> {
    if spec.device != CPU_DEVICE {
        return Err(error(ErrorKind::Device, "lerp requires cpu"));
    }

    let kind = NumericKind::from_identity(spec.dtype).ok_or_else(|| {
        error(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })?;

    Ok((kind, spec.rank() == 0))
}

pub(super) const fn is_lerp_dtype(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::F32
            | NumericKind::F64
            | NumericKind::F16
            | NumericKind::Bf16
            | NumericKind::C64
            | NumericKind::C128
    )
}

fn error(kind: ErrorKind, message: &'static str) -> TensorError {
    TensorError::new(kind, message)
}
