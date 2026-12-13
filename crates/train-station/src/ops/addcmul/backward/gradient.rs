//! `d self = g`, `d t1 = g * conj(value * t2)`, `d t2 = g * conj(value * t1)`.
//!
//! A half factor keeps `value` in f32, so the first multiply uses that f32 rather than a half
//! rounding of the scalar. A real input of a complex product receives the real component.

use crate::TensorOptions;
use crate::dtype::{DtypeIdentity, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue, sum_to, zeros_like_shape,
};
use crate::ops::cast::{CastMode, CastOptions};
use crate::ops::shared::complex;
use crate::tensor::Tensor;

use crate::ops::addcmul::scalar::AddcmulScalar;

pub(in crate::ops::addcmul) fn save(
    _value: &AddcmulScalar,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }

    let ordinal = origin.ordinal();
    if ordinal == 0 {
        return if demand.contains(0) {
            SaveKind::Layout
        } else {
            SaveKind::None
        };
    }

    let other = 3 - ordinal;
    if demand.contains(other) {
        SaveKind::Tensor
    } else if demand.contains(ordinal) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

pub(in crate::ops::addcmul) fn requested(
    value: &AddcmulScalar,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let grad = cotangent(request.cotangents())?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let saved = request.saved(SavedOrigin::input(ordinal)).ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "addcmul input layout is missing")
        })?;
        let gradient = if ordinal == 0 {
            reduce_self(grad, saved)?
        } else {
            let factor = request
                .saved(SavedOrigin::input(3 - ordinal))
                .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcmul factor is missing"))?
                .tensor()?;
            factor_gradient(grad, &factor, *value, saved.layout().shape(), saved.dtype())?
        };
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

pub(in crate::ops::addcmul) fn eager(
    value: &AddcmulScalar,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let grad = cotangent(cotangents)?;
    let self_input = saved_at(saved, 0)?;
    let t1 = saved_at(saved, 1)?;
    let t2 = saved_at(saved, 2)?;

    Ok(vec![
        reduce_self(grad, self_input)?,
        factor_gradient(grad, &t2.tensor()?, *value, t1.layout().shape(), t1.dtype())?,
        factor_gradient(grad, &t1.tensor()?, *value, t2.layout().shape(), t2.dtype())?,
    ])
}

fn reduce_self(grad: &Tensor, saved: &SavedValue) -> Result<Tensor, TensorError> {
    if grad.numel() == 0 {
        return project(
            zeros_like_shape(grad, saved.layout().shape())?,
            saved.dtype(),
        );
    }
    project(sum_to(grad, saved.layout().shape())?, saved.dtype())
}

#[allow(
    clippy::too_many_arguments,
    reason = "a factor gradient needs the cotangent, the other factor, the scalar, and the input shape"
)]
fn factor_gradient(
    grad: &Tensor,
    other: &Tensor,
    value: AddcmulScalar,
    shape: &[usize],
    dtype: DtypeIdentity,
) -> Result<Tensor, TensorError> {
    // An empty cotangent has no factor values to evaluate or materialize.
    if grad.numel() == 0 {
        return project(zeros_like_shape(grad, shape)?, dtype);
    }

    let mut scaled = other.mul(&value_tensor(other, value)?)?;
    if scaled.dtype().caps().complex {
        scaled = complex::map::apply(&scaled, &[], 9)?;
    }

    project(sum_to(&grad.mul(&scaled)?, shape)?, dtype)
}

fn value_tensor(factor: &Tensor, value: AddcmulScalar) -> Result<Tensor, TensorError> {
    let factor_kind = NumericKind::from_identity(factor.dtype().identity())
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcmul requires a numeric dtype"))?;

    if matches!(
        factor_kind,
        NumericKind::Bool
            | NumericKind::I8
            | NumericKind::U8
            | NumericKind::I16
            | NumericKind::U16
            | NumericKind::I32
            | NumericKind::U32
            | NumericKind::I64
            | NumericKind::U64
            | NumericKind::I128
            | NumericKind::U128
    ) {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "addcmul integer input has no gradient",
        ));
    }

    let kind = value_kind(factor_kind, value);
    let options = TensorOptions::new(kind.dtype()).with_device(*factor.device());
    match kind {
        NumericKind::F64 => Tensor::full_with(&[], value.coeff_f64(), options),
        NumericKind::C64 => Tensor::full_with(&[], value.coeff_c64(), options),
        NumericKind::C128 => Tensor::full_with(&[], value.coeff_c128(), options),
        _ => Tensor::full_with(&[], value.coeff_f32(), options),
    }
}

fn value_kind(factor: NumericKind, value: AddcmulScalar) -> NumericKind {
    match value {
        AddcmulScalar::Complex(_, _) => match factor {
            NumericKind::F64 | NumericKind::C128 => NumericKind::C128,
            _ => NumericKind::C64,
        },
        _ => match factor {
            NumericKind::F16 | NumericKind::Bf16 => NumericKind::F32,
            other => other,
        },
    }
}

fn project(gradient: Tensor, dtype: DtypeIdentity) -> Result<Tensor, TensorError> {
    if gradient.dtype().identity() == dtype {
        return Ok(gradient);
    }

    let kind = NumericKind::from_identity(dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcmul requires a numeric dtype"))?;
    gradient.cast_with(
        kind.dtype(),
        CastOptions {
            mode: CastMode::Truncate,
        },
    )
}

fn cotangent(cotangents: &[Tensor]) -> Result<&Tensor, TensorError> {
    cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcmul cotangent is missing"))
}

fn saved_at(saved: &[SavedValue], ordinal: usize) -> Result<&SavedValue, TensorError> {
    saved
        .get(ordinal)
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcmul saved input is missing"))
}
