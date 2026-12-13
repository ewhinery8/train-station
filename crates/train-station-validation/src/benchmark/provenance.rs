//! Measured benchmark provenance copied from the accepted correctness run.

use std::fs;
use std::path::{Path, PathBuf};

use crate::report::bundle::io_error;
use crate::worker::file_sha256;
use crate::{ValidationError, ValidationErrorKind};

use super::Publish;

pub(super) struct Provenance {
    pub(super) revision: String,
    pub(super) libtorch_version: String,
    pub(super) libtorch_revision: String,
}

pub(super) fn prepare(job: &Publish<'_>) -> Result<Provenance, ValidationError> {
    let source = &job.request.validated_run;
    let root = &job.request.output;
    for (from, to) in [
        ("build.txt", "build.txt"),
        ("environment.txt", "environment.txt"),
        ("capabilities.txt", "capabilities.txt"),
        ("doctor.txt", "doctor.txt"),
        ("ledger.txt", "sources/ledger.txt"),
        ("engines/libtorch.txt", "engines/libtorch.txt"),
        ("engines/libtorch-build.txt", "engines/libtorch-build.txt"),
        (
            "engines/libtorch-version.txt",
            "engines/libtorch-version.txt",
        ),
        ("engines/shim.txt", "engines/shim.txt"),
    ] {
        copy_required(&source.join(from), &root.join(to))?;
    }
    let build = read_required(&root.join("build.txt"))?;
    let revision = line_value(&build, "source_revision")?.to_string();
    let version_record = read_required(&root.join("engines/libtorch-version.txt"))?;
    let header = PathBuf::from(line_value(&version_record, "header")?);
    if file_sha256(&header)? != line_value(&version_record, "sha256")? {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "LibTorch version header changed since correctness validation",
        ));
    }
    verify_recorded_file(&root.join("engines/libtorch.txt"))?;
    verify_shim(root)?;
    let declared_build = read_required(&root.join("engines/libtorch-build.txt"))?;
    crate::worker::reference_provenance::verify_build_record(&declared_build)?;
    let libtorch_revision = line_value(&declared_build, "source_revision")?.to_string();
    let libtorch_version = line_value(&declared_build, "package_version")?.to_string();
    let shim_record = read_required(&root.join("engines/shim.txt"))?;
    let audited_linkage =
        crate::worker::reference_provenance::copy_optional(source, root, &shim_record)?;
    let controller = std::env::current_exe().map_err(io_error)?;
    inspect(&controller, &root.join("controller.txt"))?;
    inspect(job.candidate, &root.join("engines/candidate.txt"))?;
    let reference = job
        .candidate
        .parent()
        .map(|directory| directory.join("train-station-reference"))
        .unwrap_or_else(|| PathBuf::from("train-station-reference"));
    if reference.is_file() {
        inspect(&reference, &root.join("engines/reference.txt"))?;
        verify_worker(
            &source.join("engines/reference.txt"),
            &root.join("engines/reference.txt"),
            &root.join("engines/reference-seed.txt"),
        )?;
    } else {
        write(
            &root.join("engines/reference.txt"),
            b"reference worker unavailable\n",
        )?;
    }
    verify_worker(
        &source.join("engines/candidate.txt"),
        &root.join("engines/candidate.txt"),
        &root.join("engines/candidate-seed.txt"),
    )?;
    let rebuilt = if rebuilt_harness() {
        "rebuilt_harness=1; seed ledger is the oracle source; live worker and shim hashes are engines/*.txt and any engines/*-seed.txt is the correctness-run identity\n"
    } else {
        ""
    };
    write(
        &root.join("linkage.txt"),
        format!(
            "reference=isolated LibTorch worker; native shim and TorchConfig are verified by engines/shim.txt and engines/libtorch.txt; packaged source declaration engines/libtorch-build.txt\n{rebuilt}{audited_linkage}LD_LIBRARY_PATH={}\n",
            std::env::var("LD_LIBRARY_PATH").unwrap_or_else(|_| "unset".to_string())
        )
        .as_bytes(),
    )?;
    write(
        &root.join("comparison-policy.txt"),
        b"report_only; paired candidate/LibTorch process-repeat speedup; no ranking claim\ncomparison_criterion=configured-budget-end-to-end-v1; budgets matched, executing native teams unobserved\n",
    )?;
    write(
        &root.join("sampling-policy.txt"),
        format!(
            "fresh_process_per_repeat; repeats={}; blocks={}; AB/BA alternating by parity; min_block_ns={}\n",
            job.budget.repeats(),
            job.budget.blocks(),
            job.budget.min_block_ns()
        )
        .as_bytes(),
    )?;
    Ok(Provenance {
        revision,
        libtorch_version,
        libtorch_revision,
    })
}

fn copy_required(source: &Path, destination: &Path) -> Result<(), ValidationError> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    fs::copy(source, destination).map_err(|error| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            format!("required source artifact {}: {error}", source.display()),
        )
    })?;
    Ok(())
}

fn read_required(path: &Path) -> Result<String, ValidationError> {
    fs::read_to_string(path).map_err(|error| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            format!("required provenance artifact {}: {error}", path.display()),
        )
    })
}

fn line_value<'a>(body: &'a str, name: &str) -> Result<&'a str, ValidationError> {
    body.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                format!("required {name} provenance field is absent"),
            )
        })
}

fn verify_recorded_file(identity: &Path) -> Result<(), ValidationError> {
    let body = read_required(identity)?;
    let path = PathBuf::from(line_value(&body, "path")?);
    let expected = line_value(&body, "sha256")?;
    let actual = file_sha256(&path)?;
    if actual != expected {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!("provenance hash mismatch for {}", path.display()),
        ));
    }
    Ok(())
}

/// Live shim must match the correctness record. `TS_BENCH_REBUILT_HARNESS=1`
/// records both identities and continues; LibTorch's own hash still has to match.
fn verify_shim(root: &Path) -> Result<(), ValidationError> {
    let record = root.join("engines/shim.txt");
    let body = read_required(&record)?;
    let path = PathBuf::from(line_value(&body, "path")?);
    let actual = file_sha256(&path)?;
    if actual == line_value(&body, "sha256")? {
        return Ok(());
    }
    if rebuilt_harness() {
        write(&root.join("engines/shim-seed.txt"), body.as_bytes())?;
        inspect(&path, &record)?;
        return Ok(());
    }
    Err(ValidationError::new(
        ValidationErrorKind::Setup,
        format!("provenance hash mismatch for {}", path.display()),
    ))
}

fn verify_worker(seed: &Path, live: &Path, seed_note: &Path) -> Result<(), ValidationError> {
    let seed_body = read_required(seed)?;
    let live_body = read_required(live)?;
    if line_value(&seed_body, "sha256")? == line_value(&live_body, "sha256")? {
        return Ok(());
    }
    if rebuilt_harness() {
        write(seed_note, seed_body.as_bytes())?;
        return Ok(());
    }
    Err(ValidationError::new(
        ValidationErrorKind::Setup,
        "timed worker binary differs from the accepted correctness run",
    ))
}

fn rebuilt_harness() -> bool {
    std::env::var_os("TS_BENCH_REBUILT_HARNESS").is_some_and(|value| value == "1")
}

fn inspect(source: &Path, destination: &Path) -> Result<(), ValidationError> {
    let length = source.metadata().map_err(io_error)?.len();
    let sha = file_sha256(source)?;
    write(
        destination,
        format!(
            "path={}\nsha256={sha}\nbyte_length={length}\n",
            source.display()
        )
        .as_bytes(),
    )
}

fn write(path: &Path, body: &[u8]) -> Result<(), ValidationError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    fs::write(path, body).map_err(io_error)
}
