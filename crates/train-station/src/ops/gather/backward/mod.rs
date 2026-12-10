//! The gather adjoint: scatter-add the cotangent into zeros of the source shape.

use crate::error::TensorError;
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin};
use crate::ops::gather::backward::adjoint::scatter;
use crate::ops::shared::index_lines::nonempty_strides;
use crate::ops::shared::scatter::add_columns::ColumnRequest;
use crate::ops::shared::scatter::adjoint::cotangent_and_index;
use crate::tensor::Tensor;
pub(in crate::ops) mod adjoint;

/// `zeros(source_shape).scatter_add_(dim, index, gradient)`.
///
/// The cotangent has the index's shape, so the index is walked with its own
/// strides. The indices are checked again here: the forward result may never
/// have been realized.
pub(super) fn gather_adjoint(
    gradient: &Tensor,
    index: &Tensor,
    source: (&[usize], usize),
) -> Result<Tensor, TensorError> {
    let (source_shape, dim) = source;
    scatter(ColumnRequest {
        operation: "gather",
        parent_shape: source_shape,
        dim,
        gradient,
        index,
        index_strides: nonempty_strides(index.layout().byte_strides()),
    })
}

pub(super) fn requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let (seed, index) = cotangent_and_index("gather", request)?;
    let source = request
        .saved(SavedOrigin::input(0))
        .expect("demanded source layout is saved");

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: gather_adjoint(seed, &index, (source.layout().shape(), *dim))?,
    }])
}
