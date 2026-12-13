//! Present-zero adjoints with metadata-only saves and no reads of the seed or operand data.

use crate::error::TensorError;
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::ops::shared::zero_adjoint;
use crate::tensor::Tensor;

use super::DivFloor;

impl Differentiation for DivFloor {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: zero_adjoint::save_layout,
        vjp: zero_adjoint::requested_zero,
    });

    fn vjp(
        _attributes: &(),
        saved: &[SavedValue],
        _cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        zero_adjoint::binary_zero(saved)
    }
}

#[cfg(test)]
mod tests;
