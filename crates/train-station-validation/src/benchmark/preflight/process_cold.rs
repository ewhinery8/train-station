//! The controller owns launch and exit; a child certifies only its inner invocation.

use std::path::Path;

use crate::ValidationError;
use crate::worker::stages::StageSet;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

use super::census::digest;
use super::frozen::LIMITS;
use super::{invalid, io_error};

pub(super) fn prepare(original: &CaseRequest) -> Result<CaseRequest, ValidationError> {
    let outer = original.timing().expect("controller lifecycle");
    let inner = TimingTicket::new(
        TimingScope::ForwardCold,
        outer.iterations(),
        outer.workers(),
    )
    .with_warmup(outer.warmup())
    .with_mutant(outer.mutant())
    .with_owners(outer.owners())
    .with_shape(
        (outer.rank_a(), outer.dims_a()),
        (outer.rank_b(), outer.dims_b()),
    )
    .with_tracking(outer.tracking())
    .with_pattern(outer.pattern());

    let mut request = if StageSet::is_envelope(original.fixture()) {
        let stages = StageSet::decode(original.fixture(), outer, LIMITS)?;
        stages.validate_request(original)?;

        CaseRequest::new(
            original.case_id(),
            (original.operation_name(), original.semantic_version()),
            (
                original.attributes().to_vec(),
                stages.encode(inner, LIMITS)?,
            ),
        )
    } else {
        original.clone()
    };

    if let Some(path) = original.force_path() {
        request = if let Some(configuration) = path.configuration() {
            request.with_force_schedule(
                (path.name(), path.version()),
                (
                    configuration,
                    path.workers().expect("forced schedule owns workers"),
                ),
            )
        } else {
            request.with_force_path(path.name(), path.version())
        };
    }

    super::execute::prepare(&request.with_timing(inner))
}

fn receipt(
    directory: &Path,
    original: &CaseRequest,
    inner: &CaseRequest,
) -> Result<String, ValidationError> {
    if original.timing().map(|ticket| ticket.scope()) != Some(TimingScope::ProcessCold)
        || prepare(original)? != *inner
    {
        return Err(invalid(
            "process-cold outer/inner lifecycle binding differs",
        ));
    }

    Ok(format!(
        "process-cold-v1\nouter={}\ninner={}\nexits={}\nsequence=launch,handshake,execute,complete,close-stdin,drain,natural-exit\n",
        digest(&original.encode(LIMITS)?),
        digest(&inner.encode(LIMITS)?),
        crate::worker::file_sha256(&directory.join("exits.tsv"))?,
    ))
}

pub(super) fn publish(
    directory: &Path,
    original: &CaseRequest,
    inner: &CaseRequest,
) -> Result<(), ValidationError> {
    if original.timing().map(|ticket| ticket.scope()) == Some(TimingScope::ProcessCold) {
        std::fs::write(
            directory.join("process-cold.txt"),
            receipt(directory, original, inner)?,
        )
        .map_err(io_error)?;
    }
    Ok(())
}

pub(super) fn verify(
    directory: &Path,
    original: &CaseRequest,
    inner: &CaseRequest,
) -> Result<(), ValidationError> {
    let path = directory.join("process-cold.txt");

    if original.timing().map(|ticket| ticket.scope()) == Some(TimingScope::ProcessCold) {
        let observed = crate::report::bundle::read_bounded(&path, 1024)?;

        if observed != receipt(directory, original, inner)?.as_bytes() {
            return Err(invalid("process-cold controller receipt differs"));
        }
    } else if path.exists() {
        return Err(invalid(
            "process-cold receipt has no outer process lifecycle",
        ));
    }

    Ok(())
}
