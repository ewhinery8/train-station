//! Untimed controller census. Unresolved supported recipes fail the gate explicitly.

mod admission;
mod census;
pub(super) mod comparison;
mod comparison_report;
mod python_receipts;
pub use comparison::{Comparator, ComparisonRequest, compare};
mod deferred;
mod device_bindings;
mod execute;
pub(super) mod experiment;
mod frozen;
mod iteration;
pub(super) mod launch;
mod lifecycle;
mod lifecycle_oracle;
mod matrix;
mod ppo;
mod practical;
mod process_cold;
pub(super) mod python;
mod replay;
mod resolve;
mod selection;
#[cfg(test)]
mod tests;
mod tuning_manifest;
mod workload_lifecycle;
pub use selection::{CatalogRequest, ExactCell, list};

/// The frozen benchmark definitions shipped with the crate.
#[must_use]
pub fn catalog_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("catalog/benchmarks.tsv")
}

/// Number of definitions in the shipped catalog; every selection requires all of them.
pub(crate) const DEFINITION_COUNT: usize = 199;
pub(super) mod two_processes;
mod workload_oracle;
mod workloads;
mod write;

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::ValidationError;
use crate::worker::TimingScope;
use launch::Launcher;

pub(crate) const ALL_SCOPES: [TimingScope; 6] = [
    TimingScope::ProcessCold,
    TimingScope::ForwardCold,
    TimingScope::ForwardWarm,
    TimingScope::ForwardBackward,
    TimingScope::BackwardOnly,
    TimingScope::RetainedBackward,
];

/// Explicit census inputs. Role paths are independently hashed; declarations are never samples.
#[derive(Clone)]
pub struct PreflightRequest {
    pub execute: bool,
    pub matrices: Vec<PathBuf>,
    pub scopes: Vec<TimingScope>,
    pub cases: Vec<String>,
    pub output: PathBuf,
    pub candidate: PathBuf,
    pub reference: PathBuf,
    pub python: PathBuf,
    pub wheel: PathBuf,
    pub workload_fixtures: Option<PathBuf>,
}

/// Re-imports a completed three-role protocol smoke using the same role artifacts.
pub fn replay(
    directory: &std::path::Path,
    roles: (&std::path::Path, &std::path::Path, &std::path::Path),
) -> Result<(), ValidationError> {
    replay::run(directory, roles)
}

/// Enumerates immutable requests without calibration, timing blocks or a benchmark report.
/// A missing recipe or lifecycle proof returns an error after writing its concrete census.
pub fn run(request: PreflightRequest) -> Result<(), ValidationError> {
    if request.execute && request.cases.is_empty() {
        return Err(ValidationError::setup(
            "untimed protocol execution requires explicit bounded --cases; full enumeration remains the default",
        ));
    }

    if std::env::var_os("TS_BENCH_CASES").is_some() {
        return Err(ValidationError::setup(
            "preflight uses explicit --cases; inherited TS_BENCH_CASES would hide frozen rows",
        ));
    }

    let matrix = matrix::Matrix::read(&request.matrices)?;

    if matrix.definitions.len() != DEFINITION_COUNT {
        return Err(ValidationError::setup(format!(
            "the catalog requires {DEFINITION_COUNT} definitions, got {}",
            matrix.definitions.len()
        )));
    }

    create_output(&request.output)?;
    let hardware = train_station::runtime::HardwareProfile::detect();
    let mut census = resolve::resolve(&request, &matrix, &hardware)?;

    let adapter = crate::support_ledger::workspace_root()
        .join("crates/train-station-validation/python/reference.py");
    let python_provenance = request.output.join("python-role.json");

    for launcher in [
        Launcher::Candidate(&request.candidate),
        Launcher::Native(&request.reference),
        Launcher::Python {
            executable: &request.python,
            adapter: &adapter,
            provenance: &python_provenance,
            resolved_workers: crate::worker::granted_workers(0),
        },
    ] {
        if let Err(error) = handshake(launcher) {
            census
                .unresolved
                .insert(format!("role:{}", launcher.engine_id()), error.to_string());
        }
    }

    census.finish_admission();
    let counts = write::publish((&request, &matrix), &census, &hardware)?;
    writeln!(std::io::stdout().lock(),
        "preflight definitions={} descriptors={} selected_engine_cells={} unselected_engine_cells={} completed={} missing={}",
        matrix.definitions.len(),
        census.rows.len(),
        counts.0 * 3,
        counts.1 * 3,
        census.rows.values().filter(|row| row.completed).count() * 3,
        census.unresolved.len()
    ).map_err(io_error)?;

    if counts.0 == 0 {
        return Err(ValidationError::setup(
            "preflight selection executed no cases and selects zero descriptors",
        ));
    }

    if census.unresolved.is_empty() {
        return Ok(());
    }

    Err(ValidationError::setup(format!(
        "preflight is not dispatchable: {} unresolved prerequisites; see {}/summary.json and definitions.tsv",
        census.unresolved.len(),
        request.output.display()
    )))
}

fn handshake(launcher: Launcher<'_>) -> Result<(), ValidationError> {
    let mut worker = launcher.spawn()?;
    worker.handshake(launcher.role())?;
    worker.finish()?;

    if let Launcher::Python {
        executable,
        adapter,
        provenance,
        resolved_workers,
    } = launcher
    {
        python::verify(provenance, (executable, adapter, resolved_workers), &[])?;
    }
    Ok(())
}

pub(super) fn io_error(error: std::io::Error) -> ValidationError {
    ValidationError::process(error.to_string())
}

/// Creates a command's new output directory and any missing parents. An existing output
/// directory is refused, so no earlier result mixes into it.
pub(super) fn create_output(directory: &Path) -> Result<(), ValidationError> {
    if let Some(parent) = directory.parent() {
        std::fs::create_dir_all(parent).map_err(|error| path_error(parent, error))?;
    }

    std::fs::create_dir(directory).map_err(|error| path_error(directory, error))
}

/// An I/O failure that names the path it concerns.
pub(super) fn path_error(path: &Path, error: std::io::Error) -> ValidationError {
    ValidationError::process(format!("{}: {error}", path.display()))
}

pub(super) fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}
