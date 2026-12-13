//! Repeat-interleaved K/V heads as an immutable broadcast group axis.

use crate::{Tensor, TensorError};

pub(super) fn product(
    left: &Tensor,
    right: &Tensor,
    enable_gqa: bool,
) -> Result<Tensor, TensorError> {
    if enable_gqa && left.shape()[left.rank() - 3] != right.shape()[right.rank() - 3] {
        let heads = right.shape()[right.rank() - 3];
        let mut shape = left.shape().to_vec();
        let head_axis = left.rank() - 3;
        let repeats = shape[head_axis] / heads;
        shape[head_axis] = heads;
        shape.insert(head_axis + 1, repeats);
        let grouped = left.contiguous()?.reshape(&shape)?;

        // Keep K/V storage unchanged. Matmul broadcasts the singleton group axis,
        // and its adjoint reduces that axis into each original K/V head.
        let repeated = right.unsqueeze(-3)?;
        let output = grouped.matmul(&repeated)?;

        let mut shape = output.shape().to_vec();
        let head_axis = output.rank() - 4;
        let repeats = shape.remove(head_axis + 1);
        shape[head_axis] *= repeats;
        return output.reshape(&shape);
    }

    if left.rank() == 3 && right.rank() == 3 && left.shape()[0] == right.shape()[0] {
        left.bmm(right)
    } else {
        left.matmul(right)
    }
}
