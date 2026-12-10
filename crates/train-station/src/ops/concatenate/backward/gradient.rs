//! Split cotangents using metadata only; omit unrequested inputs.

use crate::dtype::{DtypeIdentity, NumericKind};
use crate::error::TensorError;
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
};
use crate::layout::SliceRange;
use crate::ops::cast::{CastMode, CastOptions};
use crate::tensor::Tensor;

pub(in crate::ops::concatenate) fn save(
    _: &usize,
    _: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    // Prefix extents include untracked pieces too; no primal element storage is retained.
    if origin.kind() == SavedOriginKind::Input {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

pub(in crate::ops::concatenate) fn requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let cotangent = &request.cotangents()[0];
    let mut demand = request.demand().ordinals().peekable();
    let mut gradients = Vec::with_capacity(demand.len());
    let mut start = 0;

    // Saves and demand are ordered by input ordinal, so this stays linear in input count.
    for saved in request.saves() {
        let ordinal = saved.origin().ordinal();
        let extent = saved.layout().shape()[*dim];
        if demand.peek() == Some(&ordinal) {
            let part = cotangent.slice(*dim as isize, SliceRange::new(start, start + extent))?;
            gradients.push(InputGradient {
                input_ordinal: ordinal,
                gradient: in_primal_dtype(part, saved.dtype())?,
            });
            demand.next();
        }
        start += extent;
    }

    Ok(gradients)
}

pub(in crate::ops) fn in_primal_dtype(
    part: Tensor,
    dtype: DtypeIdentity,
) -> Result<Tensor, TensorError> {
    if part.dtype().identity() == dtype {
        return Ok(part);
    }

    let target = NumericKind::from_identity(dtype).expect("join saved a built-in primal dtype");
    part.cast_with(
        target.dtype(),
        CastOptions {
            mode: CastMode::Truncate,
        },
    )
}
