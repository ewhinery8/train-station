//! Requested input gradients. F32 with both slots keeps the dedicated tangent kernel.
//! F64, half, and both complex slots share one operand pass. One requested slot skips the
//! other partial; F32 and complex single slots keep their existing kernels.

use crate::dtype::{BF16_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind, sum_to,
};
use crate::ops::shared::adjoint::pointwise::{PairDemand, PairGradients};

pub(super) fn save(_: &(), demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    match origin.kind() {
        SavedOriginKind::Input if !demand.is_empty() => SaveKind::Tensor,
        SavedOriginKind::Output if demand.contains(0) && demand.contains(1) => SaveKind::Tensor,
        _ => SaveKind::None,
    }
}

pub(super) fn vjp(_: &(), request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "pow cotangent is missing"))?;
    let base = saved_tensor(request, SavedOrigin::input(0))?;
    let exponent = saved_tensor(request, SavedOrigin::input(1))?;

    if base.dtype() != exponent.dtype() {
        let promoted_base = super::mixed::operand(&base, seed)?;
        let promoted_exponent = super::mixed::operand(&exponent, seed)?;
        let mut gradients = promoted_vjp(request, (seed, &promoted_base, &promoted_exponent))?;

        for gradient in &mut gradients {
            let original = if gradient.input_ordinal == 0 {
                &base
            } else {
                &exponent
            };
            gradient.gradient = super::mixed::operand(&gradient.gradient, original)?;
        }

        return Ok(gradients);
    }

    promoted_vjp(request, (seed, &base, &exponent))
}

fn promoted_vjp(
    request: RequestedVjp<'_>,
    operands: (&crate::Tensor, &crate::Tensor, &crate::Tensor),
) -> Result<Vec<InputGradient>, TensorError> {
    let (seed, base, exponent) = operands;
    let demand = request.demand();

    if demand.is_empty() {
        return Ok(vec![]);
    }

    let identity = seed.dtype().identity();
    let both = demand.contains(0) && demand.contains(1);

    if identity == F32_DTYPE.identity() && both {
        let result = saved_tensor(request, SavedOrigin::output(0))?;
        let (base_gradient, exponent_gradient) =
            super::backward::tangent::pow_tangents(seed, [base, exponent, &result])?;

        return Ok(vec![
            InputGradient {
                input_ordinal: 0,
                gradient: sum_to(&base_gradient, base.shape())?,
            },
            InputGradient {
                input_ordinal: 1,
                gradient: sum_to(&exponent_gradient, exponent.shape())?,
            },
        ]);
    }

    if super::is_complex(identity) && both {
        let mut gradients = super::backward::complex_adjoint::tangents(seed, base, exponent)?;
        return Ok(vec![
            InputGradient {
                input_ordinal: 0,
                gradient: gradients.remove(0),
            },
            InputGradient {
                input_ordinal: 1,
                gradient: gradients.remove(0),
            },
        ]);
    }

    if real_wide(identity) {
        return reduced_real((seed, base, exponent), demand);
    }

    let mut gradients = Vec::with_capacity(demand.len());
    for ordinal in demand.ordinals() {
        let gradient = if super::is_complex(identity) {
            super::backward::complex_adjoint::tangent(seed, [base, exponent], ordinal)?
        } else {
            super::kernels::dtyped::tangent(seed, [base, exponent], ordinal)?
        };

        let shape = if ordinal == 0 {
            base.shape()
        } else {
            exponent.shape()
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: sum_to(&gradient, shape)?,
        });
    }

    Ok(gradients)
}

fn real_wide(identity: DtypeIdentity) -> bool {
    identity == F64_DTYPE.identity()
        || identity == F16_DTYPE.identity()
        || identity == BF16_DTYPE.identity()
}

fn reduced_real(
    operands: (
        &crate::tensor::Tensor,
        &crate::tensor::Tensor,
        &crate::tensor::Tensor,
    ),
    demand: RequestedInputs<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let (seed, base, exponent) = operands;

    let slots = super::fused::real_slots(
        seed,
        base,
        exponent,
        PairDemand {
            left: demand.contains(0),
            right: demand.contains(1),
        },
    )?;

    let mut gradients = Vec::with_capacity(demand.len());
    match slots {
        PairGradients::Both(base_gradient, exponent_gradient) => {
            gradients.push(InputGradient {
                input_ordinal: 0,
                gradient: sum_to(&base_gradient, base.shape())?,
            });
            gradients.push(InputGradient {
                input_ordinal: 1,
                gradient: sum_to(&exponent_gradient, exponent.shape())?,
            });
        }
        PairGradients::Left(base_gradient) => gradients.push(InputGradient {
            input_ordinal: 0,
            gradient: sum_to(&base_gradient, base.shape())?,
        }),
        PairGradients::Right(exponent_gradient) => gradients.push(InputGradient {
            input_ordinal: 1,
            gradient: sum_to(&exponent_gradient, exponent.shape())?,
        }),
    }

    Ok(gradients)
}

fn saved_tensor(
    request: RequestedVjp<'_>,
    origin: SavedOrigin,
) -> Result<crate::tensor::Tensor, TensorError> {
    request
        .saved(origin)
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "pow saved operand is missing"))?
        .tensor()
}
