//! Broadcast binary VJP: one ternary pass per requested operand, then `sum_to`.

#![allow(clippy::too_many_arguments)]

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue,
};
use crate::ops::shared::adjoint::ternary::ternary_vjp;
use crate::ops::shared::bodies::TernaryBody;
use crate::ops::shared::sum::adjoint::sum_to;
use crate::tensor::Tensor;

pub(crate) fn save_both(
    _attributes: &(),
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && (demand.contains(0) || demand.contains(1)) {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(crate) fn full_pair<L, R>(
    saved: &[SavedValue],
    cotangents: &[Tensor],
    missing: &'static str,
    left_body: L,
    right_body: R,
) -> Result<Vec<Tensor>, TensorError>
where
    L: PairBody,
    R: PairBody,
{
    let gy = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))?;

    let left = saved[0].tensor()?;
    let right = saved[1].tensor()?;

    let left_grad = sum_to(&wide(gy, &left, &right, left_body)?, left.shape())?;
    let right_grad = sum_to(&wide(gy, &left, &right, right_body)?, right.shape())?;

    Ok(vec![left_grad, right_grad])
}

pub(crate) fn requested_pair<L, R>(
    request: RequestedVjp<'_>,
    missing: &'static str,
    left_body: L,
    right_body: R,
) -> Result<Vec<InputGradient>, TensorError>
where
    L: PairBody,
    R: PairBody,
{
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))?;
    let left = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))?
        .tensor()?;
    let right = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))?
        .tensor()?;

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = if ordinal == 0 {
            sum_to(&wide(gy, &left, &right, left_body)?, left.shape())?
        } else {
            sum_to(&wide(gy, &left, &right, right_body)?, right.shape())?
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

fn wide<B: PairBody>(
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
    body: B,
) -> Result<Tensor, TensorError> {
    let left_wide = left.expand(seed.shape())?;
    let right_wide = right.expand(seed.shape())?;
    body.run(seed, &left_wide, &right_wide)
}

/// The storage dispatcher for one partial derivative.
pub(crate) trait PairBody: Copy {
    fn run(self, seed: &Tensor, left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError>;
}

impl<B: TernaryBody> PairBody for B {
    fn run(self, seed: &Tensor, left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
        ternary_vjp(self, seed, left, right)
    }
}

/// A partial whose body supports the seed's real storage dtype.
#[derive(Clone, Copy)]
pub(crate) struct Dtyped<B>(pub(crate) B);

impl<B: TernaryBody> PairBody for Dtyped<B> {
    fn run(self, seed: &Tensor, left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
        crate::ops::shared::adjoint::ternary::ternary_vjp_dtyped(self.0, seed, left, right)
    }
}
