//! Exact literal inputs for the detached two-input clocks: the `eq`, `ne`, `lt`, `le`, `gt` and `ge`
//! comparisons, `div_trunc`, and the literal rows of `fmod`, `remainder`, `div_floor`, `add`, `sub`,
//! `mul` and true `div`.

use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, RunKind, TimingPattern, TimingScope, TimingTicket};
use crate::{Fixture, ValidationError, ViewRecipe};

pub(crate) const LITERAL_BINARY_TIMING_LIMITS: crate::worker::ProtocolLimits =
    crate::worker::ProtocolLimits::scaled(64 * 1024 * 1024);

pub(super) fn candidate_fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Option<Fixture>, ValidationError> {
    if let Some(fixture) = super::inputs::typed_fixture(request, ticket)? {
        return Ok(Some(fixture));
    }
    if request.operation_name() == "graph_probe"
        && request.attributes().get(..4)
            == Some(crate::ml_workload::OPCODE.to_le_bytes().as_slice())
    {
        return super::inputs::literal_workload_fixture(request, ticket);
    }
    literal_binary_fixture(request, ticket)
}

/// Whether a benchmark operation times exact two-input literals: the six comparisons and `div_trunc`.
#[inline]
pub(crate) const fn is_exact_literal_binary(operation: &str) -> bool {
    matches!(
        operation.as_bytes(),
        b"eq" | b"ne" | b"lt" | b"le" | b"gt" | b"ge" | b"div_trunc"
    )
}

/// Whether a row times exact two-input literals. The named operations always do. `fmod`,
/// `remainder`, `div_floor`, `add`, `sub`, `mul` and true `div` do only on a row that carries a
/// literal fixture: their generated F32, F64 and `_int` rows are frozen incumbent baselines with
/// empty fixtures, tracking 3 and the default wire (`remainder` and `div_floor` have no generated
/// row, so an empty fixture declines this literal path). Literal identity is therefore a per-row fact.
#[inline]
pub(crate) const fn is_literal_binary_row(operation: &str, has_fixture: bool) -> bool {
    is_exact_literal_binary(operation) || (has_fixture && is_literal_row_operation(operation))
}

/// Operations whose literal rows are opt-in beside frozen generated rows.
#[inline]
const fn is_literal_row_operation(operation: &str) -> bool {
    matches!(
        operation.as_bytes(),
        b"fmod" | b"remainder" | b"div_floor" | b"add" | b"sub" | b"mul" | b"div"
    )
}

/// Finite backward of `div_trunc` or an opt-in literal arithmetic row.
#[inline]
const fn has_literal_backward(operation: &str) -> bool {
    matches!(
        operation.as_bytes(),
        b"div_trunc" | b"fmod" | b"remainder" | b"div_floor" | b"add" | b"sub" | b"mul" | b"div"
    )
}

/// Whether the ticket's scope and tracking have a literal clock for the operation: untracked
/// repeated warm forward, plus a tracked (one or both operands) forward and backward on a
/// `div_trunc`, `fmod`, `remainder`, `div_floor`, `add`, `sub`, `mul` or true-`div` row. The backward-only,
/// retained and cold clocks have no literal form.
#[inline]
const fn has_literal_clock(operation: &str, ticket: TimingTicket) -> bool {
    match ticket.scope() {
        TimingScope::ForwardWarm => ticket.tracking() == 0,
        TimingScope::ForwardBackward => {
            has_literal_backward(operation) && matches!(ticket.tracking(), 1..=3)
        }
        _ => false,
    }
}

/// Whether a request is a literal row of an opt-in operation, as opposed to one of the named
/// literal operations.
#[cfg(feature = "libtorch-reference")]
#[inline]
pub(in crate::worker) fn is_opt_in_literal_row(request: &CaseRequest) -> bool {
    is_literal_row_operation(request.operation_name()) && !request.fixture().is_empty()
}

pub(in crate::worker) fn literal_binary_fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<Option<Fixture>, ValidationError> {
    if !is_literal_binary_row(request.operation_name(), !request.fixture().is_empty()) {
        return Ok(None);
    }
    if request.fixture().is_empty() && ticket.scope() != TimingScope::ForwardWarm {
        if request.operation_name() == "div_trunc" {
            return Err(ValidationError::setup(
                "div_trunc backward timing requires literal operands",
            ));
        }
        return Ok(None);
    }

    if request.semantic_version() != "1.0.0"
        || !request.attributes().is_empty()
        || !matches!(
            request.run_kind(),
            RunKind::Forward | RunKind::DispatchProof
        )
        || request.seed().is_some()
        || request.force_path().is_some()
        || !has_literal_clock(request.operation_name(), ticket)
        || ticket.pattern() != TimingPattern::Repeated
        || ticket.owners() > 1
    {
        return Err(ValidationError::setup(
            "Literal binary timing requires literal repeated warm forward, or finite backward on a div_trunc, fmod, remainder, div_floor, add, sub, mul or div row, without a seed or forced path",
        ));
    }

    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS)?;

    if fixture.bases().len() != 2
        || fixture.tensors().len() != 2
        || fixture.output_ordinals() != [0]
    {
        return Err(ValidationError::setup(
            "Literal binary timing requires exactly two literal operands",
        ));
    }

    for ((base, tensor), (rank, dimensions)) in fixture.bases().iter().zip(fixture.tensors()).zip([
        (ticket.rank_a(), ticket.dims_a()),
        (ticket.rank_b(), ticket.dims_b()),
    ]) {
        if usize::from(rank) > dimensions.len()
            || tensor.shape()
                != dimensions[..usize::from(rank)]
                    .iter()
                    .map(|&extent| extent as usize)
                    .collect::<Vec<_>>()
            || tensor.base_id() != base.id()
            || tensor.leaf_id().is_some()
            || matches!(base.dtype(), "c64" | "c128")
        {
            return Err(ValidationError::setup(
                "Literal binary dtype, identity or shape differs from its ticket",
            ));
        }
    }

    // Bool subtraction is refused by the operation. A literal row must not time it.
    if request.operation_name() == "sub"
        && fixture.bases().iter().any(|base| base.dtype() == "bool")
    {
        return Err(ValidationError::setup(
            "bool subtraction has no literal timing row",
        ));
    }

    // A view's leaf gradient has its storage's shape, which the ticket's logical shapes (and so the
    // matched gradient bytes) do not describe, so the backward clock times plain operands only.
    if ticket.scope() == TimingScope::ForwardBackward && !is_plain(&fixture) {
        return Err(ValidationError::setup(
            "Literal backward timing requires plain contiguous operands; a view is forward-only",
        ));
    }

    // An integer or Bool has no gradient. Tracking one would fail inside setup, so the intake
    // refuses it before the clock.
    if ticket.scope() == TimingScope::ForwardBackward
        && fixture.bases().iter().enumerate().any(|(index, base)| {
            ticket.tracks(index) && !matches!(base.dtype(), "f16" | "bf16" | "f32" | "f64")
        })
    {
        return Err(ValidationError::setup(
            "Literal backward tracks only a differentiable operand",
        ));
    }

    // The import owner checks actual recipe-derived shape/strides/offset against
    // every descriptor. Native imports consume those descriptors directly, so
    // both endpoints establish this proof before entering their clocks.
    drop(fixture.import_with(LITERAL_BINARY_TIMING_LIMITS)?);
    Ok(Some(fixture))
}

/// Rounded-division clocks dispose prepared leaf owners after each successful iteration.
pub(in crate::worker) fn completes_div_trunc(request: &CaseRequest) -> bool {
    request.operation_name() == "div_trunc"
        && !request.fixture().is_empty()
        && request
            .timing()
            .is_some_and(|ticket| ticket.scope() == TimingScope::ForwardBackward)
}

/// Whether every operand is a whole row-major base with no view recipe or offset.
fn is_plain(fixture: &Fixture) -> bool {
    fixture
        .tensors()
        .iter()
        .zip(fixture.bases())
        .all(|(tensor, base)| {
            let Some(dtype) = FixtureDtype::named(base.dtype()) else {
                return false;
            };
            let mut stride = dtype.width as isize;
            let mut row_major = vec![0; tensor.shape().len()];
            for axis in (0..row_major.len()).rev() {
                row_major[axis] = stride;
                stride *= tensor.shape()[axis] as isize;
            }

            matches!(tensor.view_recipe(), ViewRecipe::Identity)
                && tensor.byte_offset() == 0
                && base.shape() == tensor.shape()
                && tensor.byte_strides() == row_major
        })
}

/// New mixed floor clocks retire the prepared leaf slots as well as returned handles.
pub(in crate::worker) fn completes_mixed_floor(request: &CaseRequest, fixture: &Fixture) -> bool {
    request.operation_name() == "div_floor"
        && request
            .timing()
            .is_some_and(|ticket| ticket.scope() == TimingScope::ForwardBackward)
        && fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "f32" | "f64"))
        && fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "i32" | "i64"))
}

/// A half `div_floor` or `remainder` backward row whose native clock retires the prepared leaf
/// slots with the returned handles, like the mixed floor clock. The candidate refuses every half
/// `div_floor` row and every half-result `remainder` row.
#[cfg(feature = "libtorch-reference")]
pub(in crate::worker) fn completes_half_floor(request: &CaseRequest, fixture: &Fixture) -> bool {
    matches!(request.operation_name(), "div_floor" | "remainder")
        && request
            .timing()
            .is_some_and(|ticket| ticket.scope() == TimingScope::ForwardBackward)
        && fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "f16" | "bf16"))
}

#[cfg(feature = "libtorch-reference")]
pub(in crate::worker) fn native_fixture(
    request: &CaseRequest,
    ticket: TimingTicket,
) -> Result<(Option<Fixture>, bool), ValidationError> {
    if let Some(fixture) = super::inputs::typed_fixture(request, ticket)? {
        if ticket.mutant() != crate::worker::TimingMutant::None {
            return Err(ValidationError::setup(
                "native typed timing rejects planted work faults",
            ));
        }
        return Ok((Some(fixture), true));
    }

    let binary = literal_binary_fixture(request, ticket)?;
    if binary.is_some() && ticket.mutant() != crate::worker::TimingMutant::None {
        return Err(ValidationError::setup(
            "native literal binary clock does not implement candidate timing faults",
        ));
    }

    let workload = super::literal_workload_fixture(request, ticket)?;
    // The named operations retire per recipe (`native_timed_completion::handles_recipe`).
    // `fmod`, `remainder`, `div_floor`, `add`, `sub`, `mul` and `div` share `RecipeId` with frozen
    // generated rows (or, for `remainder` and `div_floor`, a recipe no generated row uses), so only
    // a fixture-carrying row retires; generated rows and the `_int` / `_f64` names keep
    // their frozen clock.

    let completed = workload.is_some()
        || (binary.is_some() && is_literal_row_operation(request.operation_name()));

    let literal = binary
        .or(workload)
        .or(super::literal_matmul_fixture(request, ticket)?);
    Ok((literal, completed))
}
