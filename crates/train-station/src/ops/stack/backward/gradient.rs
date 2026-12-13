//! Select only requested input cotangents from the inserted axis.

use crate::error::TensorError;
use crate::gradtrack::{InputGradient, RequestedVjp};
use crate::ops::concatenate::in_primal_dtype;

pub(in crate::ops::stack) fn requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let cotangent = &request.cotangents()[0];
    let mut demand = request.demand().ordinals().peekable();
    let mut gradients = Vec::with_capacity(demand.len());

    for saved in request.saves() {
        let ordinal = saved.origin().ordinal();
        if demand.peek() != Some(&ordinal) {
            continue;
        }

        let part = cotangent.select(*dim as isize, ordinal as i64)?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: in_primal_dtype(part, saved.dtype())?,
        });

        demand.next();
    }

    Ok(gradients)
}
