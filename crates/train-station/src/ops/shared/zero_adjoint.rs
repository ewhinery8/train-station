//! Present-zero adjoints of piecewise-constant float operations: metadata-only saves and no reads
//! of the seed or the operand data.

use crate::dtype::NumericKind;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue,
};
use crate::tensor::Tensor;

/// Requested-input save plan: a layout for each demanded input, nothing else.
pub(crate) fn save_layout<A>(
    _attributes: &A,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

/// Requested-input VJP: a positive zero at each demanded input's own shape and dtype.
pub(crate) fn requested_zero<A>(
    _attributes: &A,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let saved = request
            .saved(SavedOrigin::input(ordinal))
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "input layout is missing"))?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: zero(saved)?,
        });
    }
    Ok(gradients)
}

/// Legacy VJP of a binary operation: one zero per saved input layout.
pub(crate) fn binary_zero(saved: &[SavedValue]) -> Result<Vec<Tensor>, TensorError> {
    Ok(vec![zero(&saved[0])?, zero(&saved[1])?])
}

fn zero(saved: &SavedValue) -> Result<Tensor, TensorError> {
    let kind = NumericKind::from_identity(saved.dtype()).expect("built-in operand dtype");
    Tensor::zeros_for(saved.layout().shape(), kind.dtype())
}
