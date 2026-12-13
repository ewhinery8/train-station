//! `d start = g * conj(1 - w)`, `d end = g * conj(w)`, `d weight = g * conj(end - start)`.
//!
//! A real weight has a trivial conjugate. A half factor is widened to f32 before the product, and
//! the input gradient rounds back to half once. A real input of a complex product receives the
//! real component.

#![allow(
    clippy::too_many_arguments,
    reason = "a gradient slot needs the weight, cotangent, ordinal and saved input"
)]

use crate::TensorOptions;
use crate::dtype::{C64, C128, DtypeIdentity, F32_DTYPE, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue, sum_to_mul, zeros_like_shape,
};
use crate::ops::cast::{CastMode, CastOptions};
use crate::tensor::Tensor;

use crate::ops::lerp::scalar::{LerpScalar, LerpWeight};

pub(in crate::ops::lerp) fn save(
    weight: &LerpWeight,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }

    let ordinal = origin.ordinal();
    match weight {
        LerpWeight::Scalar(_) => SaveKind::None,
        LerpWeight::Tensor => match ordinal {
            0 | 1 if demand.contains(2) => SaveKind::Tensor,
            2 if demand.contains(0) || demand.contains(1) => SaveKind::Tensor,
            _ => SaveKind::None,
        },
    }
}

pub(in crate::ops::lerp) fn requested(
    weight: &LerpWeight,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let grad = cotangent(request.cotangents())?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let saved = request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "lerp input layout is missing"))?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: one_gradient(weight, grad, ordinal, request, saved)?,
        });
    }

    Ok(gradients)
}

pub(in crate::ops::lerp) fn eager(
    weight: &LerpWeight,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let grad = cotangent(cotangents)?;
    let count = match weight {
        LerpWeight::Scalar(_) => 2,
        LerpWeight::Tensor => 3,
    };

    let mut gradients = Vec::with_capacity(count);
    for ordinal in 0..count {
        let input = saved_at(saved, ordinal)?;
        gradients.push(gradient_saved(weight, grad, ordinal, saved, input)?);
    }

    Ok(gradients)
}

fn one_gradient(
    weight: &LerpWeight,
    grad: &Tensor,
    ordinal: usize,
    request: RequestedVjp<'_>,
    saved: &SavedValue,
) -> Result<Tensor, TensorError> {
    match weight {
        LerpWeight::Scalar(value) => scalar_gradient(grad, *value, ordinal == 0, saved),
        LerpWeight::Tensor => tensor_gradient(
            grad,
            ordinal,
            |index| {
                request
                    .saved(SavedOrigin::input(index))
                    .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "lerp factor is missing"))
                    .and_then(SavedValue::tensor)
            },
            saved,
        ),
    }
}

fn gradient_saved(
    weight: &LerpWeight,
    grad: &Tensor,
    ordinal: usize,
    saved: &[SavedValue],
    input: &SavedValue,
) -> Result<Tensor, TensorError> {
    match weight {
        LerpWeight::Scalar(value) => scalar_gradient(grad, *value, ordinal == 0, input),
        LerpWeight::Tensor => tensor_gradient(
            grad,
            ordinal,
            |index| saved_at(saved, index).and_then(SavedValue::tensor),
            input,
        ),
    }
}

fn scalar_gradient(
    grad: &Tensor,
    value: LerpScalar,
    start_side: bool,
    saved: &SavedValue,
) -> Result<Tensor, TensorError> {
    let factor = scalar_factor(grad, value, start_side)?;
    reduced(grad, factor, saved.layout().shape(), saved.dtype())
}

fn tensor_gradient(
    grad: &Tensor,
    ordinal: usize,
    load: impl Fn(usize) -> Result<Tensor, TensorError>,
    saved: &SavedValue,
) -> Result<Tensor, TensorError> {
    // The endpoint difference need not have a representable nonempty broadcast layout.
    if grad.numel() == 0 {
        return project(
            zeros_like_shape(grad, saved.layout().shape())?,
            saved.dtype(),
        );
    }

    let factor = match ordinal {
        0 => one_minus(&load(2)?)?,
        1 => load(2)?,
        2 => difference(&load(1)?, &load(0)?)?,
        _ => {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "lerp input ordinal is outside the operation",
            ));
        }
    };

    reduced(grad, factor, saved.layout().shape(), saved.dtype())
}

fn reduced(
    grad: &Tensor,
    factor: Tensor,
    shape: &[usize],
    dtype: DtypeIdentity,
) -> Result<Tensor, TensorError> {
    let widened;
    let grad = if is_half(grad) {
        widened = to_f32(grad)?;
        &widened
    } else {
        grad
    };

    // A rank-zero weight can promote the output. The reduction expects matching operand
    // dtypes and conjugates the factor itself for complex cotangents.
    let factor = project(factor, grad.dtype().identity())?;
    let product = sum_to_mul(grad, &factor, shape)?;
    project(product, dtype)
}

fn scalar_factor(
    grad: &Tensor,
    value: LerpScalar,
    start_side: bool,
) -> Result<Tensor, TensorError> {
    let kind = NumericKind::from_identity(grad.dtype().identity()).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })?;

    let compute = match kind {
        NumericKind::F16 | NumericKind::Bf16 | NumericKind::F32 => NumericKind::F32,
        NumericKind::F64 => NumericKind::F64,
        NumericKind::C64 => NumericKind::C64,
        NumericKind::C128 => NumericKind::C128,
        _ => {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "lerp requires a floating or complex dtype",
            ));
        }
    };

    let options = TensorOptions::new(compute.dtype()).with_device(*grad.device());
    match compute {
        NumericKind::F64 => {
            let weight = value.coeff_f64();
            let factor = if start_side { 1.0 - weight } else { weight };
            Tensor::full_with(&[], factor, options)
        }
        NumericKind::C64 => {
            let weight = value.coeff_c64();
            let factor = if start_side {
                C64::new(1.0 - weight.re, 0.0 - weight.im)
            } else {
                weight
            };
            Tensor::full_with(&[], factor, options)
        }
        NumericKind::C128 => {
            let weight = value.coeff_c128();
            let factor = if start_side {
                C128::new(1.0 - weight.re, 0.0 - weight.im)
            } else {
                weight
            };
            Tensor::full_with(&[], factor, options)
        }
        _ => {
            let weight = value.coeff_f32();
            let factor = if start_side { 1.0 - weight } else { weight };
            Tensor::full_with(&[], factor, options)
        }
    }
}

fn one_minus(weight: &Tensor) -> Result<Tensor, TensorError> {
    let weight = to_compute(weight)?;
    let one = unit_like(&weight)?;
    one.sub(&weight)
}

fn difference(end: &Tensor, start: &Tensor) -> Result<Tensor, TensorError> {
    to_compute(end)?.sub(&to_compute(start)?)
}

fn unit_like(weight: &Tensor) -> Result<Tensor, TensorError> {
    let kind = NumericKind::from_identity(weight.dtype().identity()).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })?;
    let options = TensorOptions::new(kind.dtype()).with_device(*weight.device());
    match kind {
        NumericKind::F64 => Tensor::full_with(&[], 1.0f64, options),
        NumericKind::C64 => Tensor::full_with(&[], C64::new(1.0, 0.0), options),
        NumericKind::C128 => Tensor::full_with(&[], C128::new(1.0, 0.0), options),
        _ => Tensor::full_with(&[], 1.0f32, options),
    }
}

fn to_compute(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if is_half(tensor) {
        to_f32(tensor)
    } else {
        Ok(tensor.clone())
    }
}

fn to_f32(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.dtype().identity() == F32_DTYPE.identity() {
        return Ok(tensor.clone());
    }
    tensor.cast_with(
        &F32_DTYPE,
        CastOptions {
            mode: CastMode::Truncate,
        },
    )
}

fn project(gradient: Tensor, dtype: DtypeIdentity) -> Result<Tensor, TensorError> {
    if gradient.dtype().identity() == dtype {
        return Ok(gradient);
    }

    let kind = NumericKind::from_identity(dtype).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "lerp requires a floating or complex dtype",
        )
    })?;
    gradient.cast_with(
        kind.dtype(),
        CastOptions {
            mode: CastMode::Truncate,
        },
    )
}

fn is_half(tensor: &Tensor) -> bool {
    matches!(
        NumericKind::from_identity(tensor.dtype().identity()),
        Some(NumericKind::F16 | NumericKind::Bf16)
    )
}

fn cotangent(cotangents: &[Tensor]) -> Result<&Tensor, TensorError> {
    cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "lerp cotangent is missing"))
}

fn saved_at(saved: &[SavedValue], ordinal: usize) -> Result<&SavedValue, TensorError> {
    saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::input(ordinal))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "lerp saved input is missing"))
}
