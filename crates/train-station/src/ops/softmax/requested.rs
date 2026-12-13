//! Selective saves and early empty-demand return for the unary softmax rules.

use crate::gradtrack::{InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::{ErrorKind, TensorError};

pub(crate) fn save(_: &i64, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if demand.contains(0) && origin == SavedOrigin::output(0) {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(crate) fn vjp<const LOG: bool>(
    dim: &i64,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let seed = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "softmax cotangent is missing"))?;

    let output = request
        .saved(SavedOrigin::output(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "softmax saved output is missing"))?
        .tensor()?;

    let gradient = if LOG {
        crate::ops::log_softmax::from_saved_output(*dim, seed, (&output, None))?
    } else {
        super::kernels::cpu::softmax_vjp(seed, &output, *dim)?
    };

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient,
    }])
}
