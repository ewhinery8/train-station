//! The index_select adjoint: add each cotangent slice into its source slice.

use crate::error::TensorError;
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin};
use crate::ops::gather::backward::adjoint::scatter;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::scatter::add_columns::ColumnRequest;
use crate::ops::shared::scatter::adjoint::cotangent_and_index;
use crate::ops::shared::small::Small;
use crate::tensor::Tensor;

/// `zeros(source_shape).index_add_(dim, index, gradient)`.
///
/// The index is a vector along `dim`, so it is walked with stride zero on every
/// other axis of the cotangent. The indices are checked again here: the
/// forward result may never have been realized.
pub(super) fn index_select_adjoint(
    gradient: &Tensor,
    index: &Tensor,
    source: (&[usize], usize),
) -> Result<Tensor, TensorError> {
    let (source_shape, dim) = source;

    if gradient.numel() == 0 && index.numel() > 0 {
        super::kernels::cpu::check_index(
            index,
            (
                dim,
                crate::ops::shared::index_lines::nonempty_shape(source_shape)[dim],
            ),
        )?;
    }

    let rank = gradient.rank().max(1);
    let mut strides = Small::<isize, INLINE_RANK>::filled(rank, 0);
    if index.rank() == 1 && !source_shape.is_empty() {
        strides.as_mut_slice()[dim] = index.layout().byte_strides()[0];
    }

    scatter(ColumnRequest {
        operation: "index_select",
        parent_shape: source_shape,
        dim,
        gradient,
        index,
        index_strides: strides.as_slice(),
    })
}

pub(super) fn requested(
    dim: &usize,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let (seed, index) = cotangent_and_index("index_select", request)?;
    let source = request
        .saved(SavedOrigin::input(0))
        .expect("demanded source layout is saved");

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: index_select_adjoint(seed, &index, (source.layout().shape(), *dim))?,
    }])
}
