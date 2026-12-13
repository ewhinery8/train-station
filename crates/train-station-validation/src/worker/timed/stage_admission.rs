//! Lifecycle admission for frozen owning construction and practical recipes.

use train_station::runtime::CpuThreading;

use crate::ValidationError;
use crate::worker::timed::stages::StageSet;
use crate::worker::{CaseRequest, TimingMutant, TimingPattern, TimingScope, TimingTicket};

pub(super) fn validate(request: &CaseRequest, stages: &StageSet) -> Result<(), ValidationError> {
    if request.operation_name() == "graph_probe"
        && request.attributes().get(..4) == Some(36u32.to_le_bytes().as_slice())
    {
        let words = crate::contract::GraphWords::decode(request.attributes())?;
        crate::contract::validate_functional_recipe(&words)?;
        let ticket = request
            .timing()
            .ok_or_else(|| ValidationError::setup("functional VJP requires warm lifecycle"))?;
        if ticket.scope() != TimingScope::ForwardWarm
            || ticket.pattern() != TimingPattern::Repeated
            || ticket.tracking() != 0
            || ticket.workers() != 1
            || ticket.owners() > 1
            || ticket.mutant() != TimingMutant::None
            || request.force_path().is_some()
            || request.seed().is_some()
            || stages.stages().len() != 1
            || stages.helper_permission() != CpuThreading::CallerOnly
            || stages.stages()[0].seed().is_some()
        {
            return Err(ValidationError::setup(
                "functional item VJP requires its retained caller-only warm lifecycle",
            ));
        }
        return Ok(());
    }

    if crate::developer::cuda::transfer_direction(request).is_some() {
        let ticket = request
            .timing()
            .ok_or_else(|| ValidationError::setup("device transfer needs a lifecycle"))?;
        if request.force_path().is_none_or(|path| {
            path.name() != "cuda-transfer"
                || path.version() != "1.0.0"
                || path.configuration().is_some()
                || path.workers().is_some()
        }) || ticket.scope() != TimingScope::ForwardWarm
            || ticket.pattern() != TimingPattern::Repeated
            || ticket.tracking() != 0
            || ticket.owners() > 1
            || ticket.mutant() != TimingMutant::None
            || request.seed().is_some()
            || stages.stages().len() != 1
            || stages.stages()[0].seed().is_some()
        {
            return Err(ValidationError::setup(
                "device transfer requires the explicit untracked warm-copy selector",
            ));
        }
        return Ok(());
    }

    let frozen = request.operation_name() == "graph_probe"
        && request.attributes().get(..4).is_some_and(|bytes| {
            matches!(
                u32::from_le_bytes(bytes.try_into().expect("opcode width")),
                27 | 31..=34
            )
        });
    if !frozen {
        return Ok(());
    }

    let ticket = request.timing().ok_or_else(|| {
        ValidationError::setup("construction or practical lifecycle needs a ticket")
    })?;
    let words = crate::contract::GraphWords::decode(request.attributes())?;
    let control = crate::worker::experiment_controls::Control::parse(request.force_path())?;
    let practical_control = matches!(
        (words.get(0)?, control),
        (
            31,
            Some(crate::worker::experiment_controls::Control::Epilogue(_))
        ) | (
            32,
            Some(crate::worker::experiment_controls::Control::Streaming(_))
        ) | (
            33,
            Some(crate::worker::experiment_controls::Control::Destination(_))
        )
    );

    if !matches!(
        ticket.scope(),
        TimingScope::ForwardCold | TimingScope::ForwardWarm
    ) || ticket.pattern() != TimingPattern::Repeated
        || ticket.tracking() != 0
        || ticket.owners() > 1
        || ticket.mutant() != TimingMutant::None
        || request.seed().is_some()
        || (request.force_path().is_some() && !practical_control)
        || stages.stages().len() != 1
        || stages.stages()[0].seed().is_some()
    {
        return Err(ValidationError::setup(
            "construction and practical recipes require one repeated forward lifecycle without gradients, fanout or planted faults",
        ));
    }

    Ok(())
}

pub(super) const MAGIC: &[u8; 4] = b"TSPF";
pub(super) const VERSION: u32 = 1;

/// Read only the independently validated header while entering an already admitted call.
pub(super) fn permission_from_header(bytes: &[u8]) -> Result<CpuThreading, ValidationError> {
    if bytes.get(..4) != Some(MAGIC.as_slice())
        || bytes.get(4..8) != Some(VERSION.to_le_bytes().as_slice())
    {
        return Err(ValidationError::setup("unknown or truncated TSPF header"));
    }
    let flags = bytes
        .get(8..12)
        .ok_or_else(|| ValidationError::setup("truncated TSPF helper permission"))?;
    match u32::from_le_bytes(flags.try_into().expect("permission width")) {
        1 => Ok(CpuThreading::CallerOnly),
        2 => Ok(CpuThreading::HelpersAllowed),
        _ => Err(ValidationError::setup("invalid TSPF helper permission")),
    }
}

pub(super) fn stage_count(ticket: TimingTicket) -> usize {
    match ticket.pattern() {
        TimingPattern::AlternatingShape | TimingPattern::AlternatingEqualShape => 2,
        _ => 1,
    }
}
