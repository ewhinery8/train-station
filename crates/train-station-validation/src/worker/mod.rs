//! Protocol, stdio worker loops, controller CLI routing, child orchestration, doctor inspection,
//! and FFI lifetime.

pub(crate) mod admission;
mod argv;
mod command;
mod config;
mod doctor;
mod doctor_write;
pub(crate) mod experiment_controls;
#[cfg(feature = "libtorch-reference")]
mod ffi;
mod linkage;
#[cfg(feature = "libtorch-reference")]
mod native;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use native::run_seed_case as probe_native_case;
#[cfg(feature = "libtorch-reference")]
mod native_device;
#[cfg(feature = "libtorch-reference")]
#[cfg(feature = "libtorch-reference")]
mod native_timed;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use native_timed::run_timed as probe_native_timed;
mod prepared;
pub(crate) mod process;
mod protocol;
mod recipe_id;
pub(crate) mod reference_provenance;
mod registry;
mod select_leaves;
mod serve;
mod timed;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use timed::construction_smoke_request;
pub(crate) use timed::stage_snapshot;
pub(crate) use timed::stages;
#[cfg(test)]
mod observation;
mod timed_paths;
mod timed_values;
pub(crate) mod training_timing;
mod wire;

pub use doctor::file_sha256;

/// Binds a literal Package D warm request to its prepared immutable stage.
///
/// # Errors
/// Rejects requests outside the existing four-update F32 workload timing contract.
pub fn prepare_workload_timing(
    request: &CaseRequest,
) -> Result<CaseRequest, crate::ValidationError> {
    timed::prepared_literal(request)?.ok_or_else(|| {
        crate::ValidationError::setup("workload timing requires an unbound literal warm request")
    })
}

/// The directory of the executables this Cargo invocation built beside the test executable.
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) fn built_directory() -> std::path::PathBuf {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path
}

/// A worker executable for a test: the path in `variable`, else `binary` from [`built_directory`].
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) fn test_worker(variable: &str, binary: &str) -> std::path::PathBuf {
    std::env::var_os(variable)
        .map_or_else(|| built_directory().join(binary), std::path::PathBuf::from)
}

/// Runs one timed candidate request in process, for the schedule checks that sit outside `worker`.
#[cfg(test)]
pub(crate) fn probe_candidate_timed(
    registry: &CandidateRegistry,
    request: &CaseRequest,
) -> Result<WorkerOutcome, crate::ValidationError> {
    timed::execute(registry, request)
}

pub use command::run_validate;
pub use config::{BackendKind, MathMode, WorkerConfiguration, WorkerRole, WorkerSettings};
pub use doctor::car_knocker;
pub use prepared::{PreparedCase, PreparedHeader, seed_add_fixture};
pub use process::IsolatedWorker;
pub use protocol::{
    MessageKind, ProtocolLimits, decode_frame, decode_frame_with, encode_frame, encode_frame_with,
    read_frame, read_frame_with,
};
pub use recipe_id::RecipeId;
pub(crate) use registry::CandidateAttributes;
pub use registry::{CandidateCall, CandidateRegistry};
pub(crate) use select_leaves::operand_shapes;
pub use serve::{run_candidate, run_reference};
pub(crate) use timed::{
    LITERAL_BINARY_TIMING_LIMITS, fixture_snapshot, is_exact_literal_binary, is_literal_binary_row,
    is_prepared_stateful,
};
pub(crate) use timed_paths::granted_workers;
pub use wire::{
    CaseRequest, CompletedFacts, EncodedTensor, ForcePath, GradSlot, Handshake, PathId,
    PublicationRole, PublicationSlot, RunKind, TimedFacts, TimingMutant, TimingPattern,
    TimingScope, TimingTicket, WorkerOutcome,
};
