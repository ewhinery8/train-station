//! `bmm` VJP. Equal batches do not reduce. Legacy and requested paths share one product.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use crate::tensor::Tensor;

use super::Bmm;

impl Differentiation for Bmm {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<Bmm>> = Some(RequestedDifferentiation {
        save: bmm_save,
        vjp: bmm_requested,
    });

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "bmm cotangent is missing"))?;
        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;
        Ok(vec![left_gradient(gy, &right)?, right_gradient(&left, gy)?])
    }
}

fn bmm_save(_attributes: &Bmm, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    let ordinal = origin.ordinal();
    let other = if ordinal == 0 { 1 } else { 0 };
    if demand.contains(other) {
        SaveKind::Tensor
    } else if demand.contains(ordinal) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn bmm_requested(
    _attributes: &Bmm,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "bmm cotangent is missing"))?;
    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = if ordinal == 0 {
            let right = request
                .saved(SavedOrigin::input(1))
                .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "bmm right value is missing"))?
                .tensor()?;
            left_gradient(gy, &right)?
        } else {
            let left = request
                .saved(SavedOrigin::input(0))
                .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "bmm left value is missing"))?
                .tensor()?;
            right_gradient(&left, gy)?
        };
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }
    Ok(gradients)
}

fn left_gradient(gy: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    let transposed = right.transpose(-1, -2)?;
    let factor = crate::gradtrack::higher::conjugate(&transposed)?;
    gy.bmm(&factor)
}

fn right_gradient(left: &Tensor, gy: &Tensor) -> Result<Tensor, TensorError> {
    let transposed = left.transpose(-1, -2)?;
    let factor = crate::gradtrack::higher::conjugate(&transposed)?;
    factor.bmm(gy)
}
