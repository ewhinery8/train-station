//! Masked seeds retain their encoding; broadcast reductions use the canonical dtype tree.

use crate::dtype::NumericKind;
use crate::error::TensorError;
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue, sum_to,
};
use crate::ops::cast::{CastMode, CastOptions};
use crate::ops::shared::index_lines::{first_cotangent, saved_input};
use crate::tensor::Tensor;

pub(in crate::ops::where_cond) fn save(
    _: &(),
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    if origin.ordinal() == 1 {
        SaveKind::Tensor
    } else if demand.contains(origin.ordinal()) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

pub(in crate::ops::where_cond) fn requested(
    _: &(),
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = first_cotangent("where_cond", request.cotangents())?;
    let condition =
        saved_input(request.saves(), "where_cond", (1, "condition is missing"))?.tensor()?;
    let demand = request.demand();

    let mut prepared = if demand.contains(0) && demand.contains(2) {
        let (taken, other) = super::vjp::select_pair(seed, &condition)?;
        (Some(taken), Some(other))
    } else {
        (None, None)
    };

    let mut gradients = Vec::with_capacity(demand.len());
    for ordinal in demand.ordinals() {
        let saved = saved_input(request.saves(), "where_cond", (ordinal, "input is missing"))?;
        let selected = if ordinal == 0 {
            match prepared.0.take() {
                Some(tensor) => tensor,
                None => super::vjp::select_kept(seed, &condition, true)?,
            }
        } else {
            match prepared.1.take() {
                Some(tensor) => tensor,
                None => super::vjp::select_kept(seed, &condition, false)?,
            }
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: project(selected, saved)?,
        });
    }

    Ok(gradients)
}

pub(in crate::ops::where_cond) fn all(
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = first_cotangent("where_cond", cotangents)?;
    let condition = saved_input(saved, "where_cond", (1, "condition is missing"))?.tensor()?;
    let (taken, other) = super::vjp::select_pair(seed, &condition)?;

    Ok(vec![
        project(
            taken,
            saved_input(saved, "where_cond", (0, "input is missing"))?,
        )?,
        Tensor::zeros(&[])?,
        project(
            other,
            saved_input(saved, "where_cond", (2, "other is missing"))?,
        )?,
    ])
}

fn project(selected: Tensor, saved: &SavedValue) -> Result<Tensor, TensorError> {
    let gradient = sum_to(&selected, saved.layout().shape())?;

    if gradient.dtype().identity() == saved.dtype() {
        return Ok(gradient);
    }

    let dtype = NumericKind::from_identity(saved.dtype()).expect("built-in value branch");
    gradient.cast_with(
        dtype.dtype(),
        CastOptions {
            mode: CastMode::Truncate,
        },
    )
}
