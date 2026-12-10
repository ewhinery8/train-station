//! `d self = g`, `d t1 = g * conj(value / t2)`, `d t2 = -g * conj(value * t1 / t2²)`.
//!
//! A half factor keeps `value` in f32, so the quotient uses that f32 rather than a half
//! rounding of the scalar. A real input of a complex quotient receives the real component.
//! The denominator gradient needs both factors; the numerator gradient needs only `t2`.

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

use crate::ops::addcdiv::scalar::AddcdivScalar;

pub(in crate::ops::addcdiv) fn save(
    _value: &AddcdivScalar,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    match origin.ordinal() {
        0 => layout_if(demand.contains(0)),
        1 if demand.contains(2) => SaveKind::Tensor,
        1 => layout_if(demand.contains(1)),
        2 if demand.contains(1) || demand.contains(2) => SaveKind::Tensor,
        _ => SaveKind::None,
    }
}

pub(in crate::ops::addcdiv) fn requested(
    value: &AddcdivScalar,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let grad = cotangent(request.cotangents())?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let saved = saved_input(&request, ordinal)?;
        let gradient = match ordinal {
            0 => reduce_self(grad, saved)?,
            1 => {
                let divisor = saved_input(&request, 2)?.tensor()?;
                scale_numerator(grad, &divisor, *value, saved)?
            }
            _ => {
                let dividend = saved_input(&request, 1)?.tensor()?;
                let divisor = saved_input(&request, 2)?.tensor()?;
                scale_denominator(grad, &dividend, &divisor, *value, saved)?
            }
        };
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

pub(in crate::ops::addcdiv) fn eager(
    value: &AddcdivScalar,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let grad = cotangent(cotangents)?;
    let self_input = saved_at(saved, 0)?;
    let dividend = saved_at(saved, 1)?;
    let divisor = saved_at(saved, 2)?;

    Ok(vec![
        reduce_self(grad, self_input)?,
        scale_numerator(grad, &divisor.tensor()?, *value, dividend)?,
        scale_denominator(
            grad,
            &dividend.tensor()?,
            &divisor.tensor()?,
            *value,
            divisor,
        )?,
    ])
}

fn layout_if(demanded: bool) -> SaveKind {
    if demanded {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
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
    reason = "the numerator gradient needs the cotangent, the divisor, the scalar and the input save"
)]
fn scale_numerator(
    grad: &Tensor,
    divisor: &Tensor,
    value: AddcdivScalar,
    input: &SavedValue,
) -> Result<Tensor, TensorError> {
    if grad.numel() == 0 {
        return project(
            zeros_like_shape(grad, input.layout().shape())?,
            input.dtype(),
        );
    }

    let quotient = coefficient(grad, value)?.div(divisor)?;
    let factor = conjugate_if_complex(quotient)?;

    project(
        sum_to(&grad.mul(&factor)?, input.layout().shape())?,
        input.dtype(),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the denominator gradient needs the cotangent, both factors, the scalar and the input save"
)]
fn scale_denominator(
    grad: &Tensor,
    dividend: &Tensor,
    divisor: &Tensor,
    value: AddcdivScalar,
    input: &SavedValue,
) -> Result<Tensor, TensorError> {
    // Even the factor's intermediate broadcast may overflow before it meets the empty seed.
    if grad.numel() == 0 {
        return project(
            zeros_like_shape(grad, input.layout().shape())?,
            input.dtype(),
        );
    }

    let numerator = coefficient(grad, value)?.mul(dividend)?;
    let square = divisor.mul(divisor)?;
    let quotient = numerator.div(&square)?;
    let factor = conjugate_if_complex(quotient)?;
    let negated = grad.neg()?;

    project(
        sum_to(&negated.mul(&factor)?, input.layout().shape())?,
        input.dtype(),
    )
}

fn conjugate_if_complex(factor: Tensor) -> Result<Tensor, TensorError> {
    if factor.dtype().caps().complex {
        complex::map::apply(&factor, &[], 9)
    } else {
        Ok(factor)
    }
}

fn coefficient(grad: &Tensor, value: AddcdivScalar) -> Result<Tensor, TensorError> {
    let grad_kind = NumericKind::from_identity(grad.dtype().identity())
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcdiv requires a numeric dtype"))?;
    let kind = coefficient_kind(grad_kind, value)?;
    let options = TensorOptions::new(kind.dtype()).with_device(*grad.device());

    match kind {
        NumericKind::F64 => Tensor::full_with(&[], value.coeff_f64(), options),
        NumericKind::C64 => Tensor::full_with(&[], value.coeff_c64(), options),
        NumericKind::C128 => Tensor::full_with(&[], value.coeff_c128(), options),
        _ => Tensor::full_with(&[], value.coeff_f32(), options),
    }
}

fn coefficient_kind(grad: NumericKind, value: AddcdivScalar) -> Result<NumericKind, TensorError> {
    let complex = matches!(value, AddcdivScalar::Complex(_, _));
    match grad {
        NumericKind::F16 | NumericKind::Bf16 => Ok(if complex {
            NumericKind::C64
        } else {
            NumericKind::F32
        }),
        NumericKind::F32 | NumericKind::C64 => Ok(if complex { NumericKind::C64 } else { grad }),
        NumericKind::F64 | NumericKind::C128 => Ok(if complex { NumericKind::C128 } else { grad }),
        _ => Err(TensorError::new(
            ErrorKind::Gradient,
            "addcdiv integer input has no gradient",
        )),
    }
}

fn project(gradient: Tensor, dtype: DtypeIdentity) -> Result<Tensor, TensorError> {
    if gradient.dtype().identity() == dtype {
        return Ok(gradient);
    }

    let kind = NumericKind::from_identity(dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "addcdiv requires a numeric dtype"))?;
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
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcdiv cotangent is missing"))
}

fn saved_input<'a>(
    request: &RequestedVjp<'a>,
    ordinal: usize,
) -> Result<&'a SavedValue, TensorError> {
    request
        .saved(SavedOrigin::input(ordinal))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcdiv input layout is missing"))
}

fn saved_at(saved: &[SavedValue], ordinal: usize) -> Result<&SavedValue, TensorError> {
    saved
        .get(ordinal)
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "addcdiv saved input is missing"))
}
