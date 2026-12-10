//! Exact typed promotion inputs share the ordinary correctness fixture wire.

use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, RecipeId, RunKind, TimingPattern, TimingScope, TimingTicket};
use crate::{Fixture, ValidationError, ViewRecipe};

pub(in crate::worker::timed) fn is_typed_exact(request: &CaseRequest) -> bool {
    !request.fixture().is_empty()
        && matches!(
            request.operation_name(),
            "abs_int"
                | "neg_int"
                | "sign_int"
                | "square_int"
                | "relu_int"
                | "clamp_int"
                | "maximum_int"
                | "minimum_int"
                | "min_int"
                | "max_int"
                | "argmin_int"
                | "argmax_int"
                | "min_dim"
                | "max_dim"
                | "min_all"
                | "max_all"
                | "matmul"
                | "matmul_int"
                | "bmm_int"
                | "linear_int"
                | "cross_entropy"
                | "cross_entropy_f64"
                | "layer_norm"
                | "layer_norm_f64"
                | "rms_norm"
                | "rms_norm_f64"
        )
}

pub(in crate::worker::timed) fn typed_fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Option<Fixture>, ValidationError> {
    if !is_typed_exact(request) {
        return Ok(None);
    }

    let fixture = Fixture::decode_with(
        request.fixture(),
        super::super::LITERAL_BINARY_TIMING_LIMITS,
    )?;
    // Legacy F32 Matmul literals keep their existing ticket/leaf transport.
    if request.operation_name() == "matmul"
        && fixture.bases().iter().all(|base| base.dtype() == "f32")
    {
        return Ok(None);
    }

    let backward = matches!(
        ticket.scope(),
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );

    if ticket.pattern() != TimingPattern::Repeated
        || ticket.owners() > 1
        || matches!(
            ticket.scope(),
            TimingScope::ProcessCold | TimingScope::ForwardCold
        )
        || request.semantic_version() != "1.0.0"
        || (!backward
            && (request.run_kind() != RunKind::Forward
                || request.seed().is_some()
                || ticket.tracking() != 0))
        || (backward
            && (request.run_kind() != RunKind::Vjp
                || request.seed().is_none()
                || ticket.tracking() == 0))
    {
        return Err(ValidationError::setup(
            "typed timing requires exact repeated single-owner warm forward or explicitly seeded backward",
        ));
    }

    let recipe = RecipeId::from_contract(request.operation_name(), request.semantic_version())
        .ok_or_else(|| ValidationError::setup("typed timing operation has no native recipe"))?;
    let ordinals: Vec<_> = (0..recipe.output_count() as u32).collect();

    if fixture.tensors().is_empty()
        || fixture.output_ordinals() != ordinals
        || fixture.bases().iter().any(|base| base.device() != "cpu")
        || fixture
            .tensors()
            .iter()
            .enumerate()
            .any(|(index, tensor)| tensor.leaf_id().is_some() != ticket.tracks(index))
    {
        return Err(ValidationError::setup(
            "typed timing must retain CPU inputs, requested outputs and exact gradient demand",
        ));
    }

    for (tensor, (rank, dimensions)) in fixture.tensors().iter().take(2).zip([
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    ]) {
        if usize::from(rank) > dimensions.len()
            || tensor.shape()
                != dimensions[..usize::from(rank)]
                    .iter()
                    .map(|&extent| extent as usize)
                    .collect::<Vec<_>>()
        {
            return Err(ValidationError::setup(
                "typed timing ticket differs from exact input shape",
            ));
        }
    }

    if backward && !independent_whole_leaves(&fixture) {
        return Err(ValidationError::setup(
            "typed backward timing requires independent whole identity leaves",
        ));
    }

    drop(fixture.import_with(super::super::LITERAL_BINARY_TIMING_LIMITS)?);
    Ok(Some(fixture))
}

fn independent_whole_leaves(fixture: &Fixture) -> bool {
    let mut bases = std::collections::HashSet::new();
    fixture.tensors().iter().all(|tensor| {
        let Some(base) = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
        else {
            return false;
        };
        let Some(dtype) = FixtureDtype::named(base.dtype()) else {
            return false;
        };

        let mut stride = dtype.width as isize;
        let mut row_major = vec![0; tensor.shape().len()];
        for axis in (0..row_major.len()).rev() {
            row_major[axis] = stride;
            stride *= tensor.shape()[axis] as isize;
        }

        bases.insert(tensor.base_id())
            && matches!(tensor.view_recipe(), ViewRecipe::Identity)
            && tensor.byte_offset() == 0
            && base.shape() == tensor.shape()
            && tensor.byte_strides() == row_major
    })
}
