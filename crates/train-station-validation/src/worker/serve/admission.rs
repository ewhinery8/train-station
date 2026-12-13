//! Admission resolves metadata and publishes a separate nonnumerical receipt.

use std::io::Write;

use crate::ValidationError;
use crate::worker::{MessageKind, WorkerOutcome, WorkerRole};

pub(super) fn serve(
    session: &super::StdioSession<'_>,
    payload: &[u8],
    stdout: &mut impl Write,
) -> Result<(), ValidationError> {
    let admission = crate::worker::admission::Admission::decode(payload)?;
    let bytes = match admission.validate(session.registry, session.role) {
        Ok(workers) => crate::worker::encode_frame_with(
            MessageKind::Admission,
            &crate::worker::admission::receipt(
                match session.role {
                    WorkerRole::Candidate => "candidate",
                    WorkerRole::Reference => "libtorch",
                },
                &admission,
                workers,
            )?,
            session.limits,
        )?,
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        }
        .encode(admission.request.case_id(), session.limits)?,
    };

    stdout
        .write_all(&bytes)
        .map_err(|error| ValidationError::process(error.to_string()))?;
    stdout
        .flush()
        .map_err(|error| ValidationError::process(error.to_string()))?;
    Ok(())
}
