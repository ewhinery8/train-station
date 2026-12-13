//! Environment and linkage inspection for worker binaries and the reference artifact.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use train_station::io::Sha256;

use super::linkage::{names_torch, needed_libraries};
use super::{
    BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
    WorkerSettings, seed_add_fixture,
};
use crate::report::JsonValue;
use crate::{ValidationError, ValidationErrorKind};

/// How [`car_knocker`] locates the provisioned LibTorch prefix.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum LibtorchProbe {
    Default,
    Prefix(PathBuf),
    Absent,
}

/// CLI paths for `doctor --candidate --reference --reference-artifact --output`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DoctorRequest {
    candidate: PathBuf,
    output: PathBuf,
    reference: Option<PathBuf>,
    reference_artifact: Option<PathBuf>,
    libtorch: LibtorchProbe,
}

impl DoctorRequest {
    pub fn new(candidate: PathBuf, output: PathBuf) -> Self {
        Self {
            candidate,
            output,
            reference: None,
            reference_artifact: None,
            libtorch: LibtorchProbe::Default,
        }
    }

    #[inline]
    pub fn with_reference(mut self, reference: Option<PathBuf>) -> Self {
        self.reference = reference;
        self
    }

    #[inline]
    pub fn with_reference_artifact(mut self, reference_artifact: Option<PathBuf>) -> Self {
        self.reference_artifact = reference_artifact;
        self
    }

    #[inline]
    pub fn with_libtorch(mut self, libtorch: LibtorchProbe) -> Self {
        self.libtorch = libtorch;
        self
    }

    #[inline]
    pub fn candidate(&self) -> &Path {
        &self.candidate
    }

    #[inline]
    pub fn output(&self) -> &Path {
        &self.output
    }

    #[inline]
    pub fn reference(&self) -> Option<&Path> {
        self.reference.as_deref()
    }

    #[inline]
    pub fn reference_artifact(&self) -> Option<&Path> {
        self.reference_artifact.as_deref()
    }

    #[inline]
    pub const fn libtorch(&self) -> &LibtorchProbe {
        &self.libtorch
    }
}

/// Doctor classification for one engine. Not a silent pass when evidence is missing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EngineStatus {
    Pass,
    Unsupported,
    HarnessError,
    Incomplete,
}

impl EngineStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Unsupported => "unsupported",
            Self::HarnessError => "harness_error",
            Self::Incomplete => "incomplete",
        }
    }
}

/// Linkage and handshake inspection for one worker role.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct EngineInspection {
    role: WorkerRole,
    status: EngineStatus,
    reason: Option<String>,
    native_accepted: bool,
}

impl EngineInspection {
    fn new(role: WorkerRole, status: EngineStatus, reason: Option<String>) -> Self {
        Self {
            role,
            status,
            reason,
            native_accepted: false,
        }
    }

    fn with_native_accepted(mut self, native_accepted: bool) -> Self {
        self.native_accepted = native_accepted;
        self
    }

    #[inline]
    pub const fn role(&self) -> WorkerRole {
        self.role
    }

    #[inline]
    pub const fn status(&self) -> EngineStatus {
        self.status
    }

    #[inline]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    #[inline]
    pub const fn native_accepted(&self) -> bool {
        self.native_accepted
    }
}

/// Combined candidate/reference doctor result.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DoctorReport {
    candidate: EngineInspection,
    reference: EngineInspection,
    complete_oracle: bool,
}

impl DoctorReport {
    #[inline]
    pub const fn candidate(&self) -> &EngineInspection {
        &self.candidate
    }

    #[inline]
    pub const fn reference(&self) -> &EngineInspection {
        &self.reference
    }

    #[inline]
    pub const fn complete_oracle(&self) -> bool {
        self.complete_oracle
    }
}

/// Environment and linkage check for candidate and reference worker artifacts.
///
/// `car_knocker` is the railroad name for this inspection helper.
pub fn car_knocker(request: &DoctorRequest) -> Result<DoctorReport, ValidationError> {
    let candidate = inspect_candidate(request.candidate())?;
    let reference = inspect_reference(request)?;
    let complete_oracle = request.reference_artifact().is_some()
        && !matches!(
            reference.status(),
            EngineStatus::Incomplete | EngineStatus::HarnessError
        )
        && reference.native_accepted();

    Ok(DoctorReport {
        candidate,
        reference,
        complete_oracle,
    })
}

fn run_seed(worker: &mut IsolatedWorker) -> Result<bool, ValidationError> {
    let request = CaseRequest::new(
        "seed-add",
        ("add", "1.0.0"),
        (Vec::new(), seed_add_fixture().encode()?),
    );
    match worker.execute(&request)? {
        WorkerOutcome::Outputs(outputs) => Ok(!outputs.is_empty()),
        WorkerOutcome::Checked { outputs, .. } => Ok(!outputs.is_empty()),
        WorkerOutcome::Timed { .. } | WorkerOutcome::Completed { .. } => {
            Err(ValidationError::process("doctor received a timed outcome"))
        }
        WorkerOutcome::Failure { message, .. } => Err(ValidationError::process(message)),
    }
}

pub(crate) fn write_report(
    request: &DoctorRequest,
    report: &DoctorReport,
) -> Result<(), ValidationError> {
    super::doctor_write::write_report(request, report)
}

fn inspect_candidate(path: &Path) -> Result<EngineInspection, ValidationError> {
    if !path.exists() {
        return Ok(EngineInspection::new(
            WorkerRole::Candidate,
            EngineStatus::HarnessError,
            Some("candidate executable missing".to_string()),
        ));
    }

    if let Ok(needed) = needed_libraries(path)
        && needed.iter().any(|name| names_torch(name))
    {
        return Ok(EngineInspection::new(
            WorkerRole::Candidate,
            EngineStatus::HarnessError,
            Some("candidate Torch contamination in DT_NEEDED".to_string()),
        ));
    }

    inspect_candidate_runtime(path)
}

fn inspect_candidate_runtime(path: &Path) -> Result<EngineInspection, ValidationError> {
    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )?;
    let mut worker = IsolatedWorker::spawn(path, config)?;
    if let Err(error) = worker.handshake(WorkerRole::Candidate) {
        return Ok(EngineInspection::new(
            WorkerRole::Candidate,
            EngineStatus::HarnessError,
            Some(error.message().to_string()),
        ));
    }

    if let Ok(maps) = worker.loader_maps()
        && maps.lines().any(names_torch)
    {
        let _ = worker.shutdown();
        return Ok(EngineInspection::new(
            WorkerRole::Candidate,
            EngineStatus::HarnessError,
            Some("candidate Torch contamination in loader maps".to_string()),
        ));
    }

    match run_seed(&mut worker) {
        Ok(true) => {
            let _ = worker.shutdown();
            Ok(EngineInspection::new(
                WorkerRole::Candidate,
                EngineStatus::Pass,
                None,
            ))
        }
        Ok(false) | Err(_) => {
            let _ = worker.shutdown();
            Ok(EngineInspection::new(
                WorkerRole::Candidate,
                EngineStatus::HarnessError,
                Some("candidate seed case failed".to_string()),
            ))
        }
    }
}

fn inspect_reference(request: &DoctorRequest) -> Result<EngineInspection, ValidationError> {
    let prefix = resolve_prefix(request.libtorch());
    let prefix_ok = prefix
        .as_ref()
        .is_some_and(|path| path.join("share/cmake/Torch/TorchConfig.cmake").is_file());

    if let Some(binary) = request.reference() {
        return inspect_requested_reference(binary, request, prefix_ok);
    }

    if !prefix_ok {
        return Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::Unsupported,
            Some("LibTorch prefix not found".to_string()),
        ));
    }

    if request.reference_artifact().is_none() {
        return Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::Incomplete,
            Some("reference artifact provenance missing".to_string()),
        ));
    }

    match verify_artifact(request, prefix.as_deref())? {
        Some(reason) => Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::HarnessError,
            Some(reason),
        )),
        None => Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::Incomplete,
            Some("reference binary not requested; native acceptance incomplete".to_string()),
        )),
    }
}

fn inspect_requested_reference(
    binary: &Path,
    request: &DoctorRequest,
    prefix_ok: bool,
) -> Result<EngineInspection, ValidationError> {
    if !binary.exists() {
        return Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::HarnessError,
            Some("requested reference executable missing".to_string()),
        ));
    }

    if let Some(reason) = verify_artifact(request, resolve_prefix(request.libtorch()).as_deref())? {
        return Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::HarnessError,
            Some(reason),
        ));
    }

    if !prefix_ok {
        return Ok(EngineInspection::new(
            WorkerRole::Reference,
            EngineStatus::Unsupported,
            Some("reference artifact present but LibTorch runtime is absent".to_string()),
        ));
    }

    handshake_reference(binary)
}

fn handshake_reference(binary: &Path) -> Result<EngineInspection, ValidationError> {
    let config = WorkerConfiguration::new(
        WorkerRole::Reference,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )?;
    let mut worker = IsolatedWorker::spawn(binary, config)?;

    match worker.handshake(WorkerRole::Reference) {
        Ok(_) => {
            let native = run_seed(&mut worker).unwrap_or(false);
            let _ = worker.shutdown();

            if native {
                Ok(
                    EngineInspection::new(WorkerRole::Reference, EngineStatus::Pass, None)
                        .with_native_accepted(true),
                )
            } else {
                Ok(EngineInspection::new(
                    WorkerRole::Reference,
                    EngineStatus::Incomplete,
                    Some("handshake succeeded but native acceptance is incomplete".to_string()),
                ))
            }
        }
        Err(error) => {
            let _ = worker.shutdown();
            Ok(EngineInspection::new(
                WorkerRole::Reference,
                EngineStatus::HarnessError,
                Some(error.message().to_string()),
            ))
        }
    }
}

fn resolve_prefix(probe: &LibtorchProbe) -> Option<PathBuf> {
    match probe {
        LibtorchProbe::Absent => None,
        LibtorchProbe::Prefix(path) => Some(path.clone()),
        LibtorchProbe::Default => default_prefix(),
    }
}

fn default_prefix() -> Option<PathBuf> {
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = crate_root.join("../..").join("libtorch/libtorch");
    let cwd = PathBuf::from("libtorch/libtorch");
    [workspace, cwd]
        .into_iter()
        .find(|path| path.join("share/cmake/Torch/TorchConfig.cmake").is_file())
}

fn verify_artifact(
    request: &DoctorRequest,
    prefix: Option<&Path>,
) -> Result<Option<String>, ValidationError> {
    let Some(path) = request.reference_artifact() else {
        return Ok(None);
    };

    if !path.exists() {
        return Ok(Some("reference artifact file missing".to_string()));
    }

    let bytes = fs::read(path)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))?;
    let value = crate::report::parse_json(&bytes)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Parse, error.to_string()))?;
    let object = value.as_object().ok_or_else(|| {
        ValidationError::new(ValidationErrorKind::Parse, "artifact must be object")
    })?;

    let version = object.get("version").and_then(JsonValue::as_str);
    if version.is_some_and(|item| item != "2.14.0") {
        return Ok(Some("reference artifact version is not 2.14.0".to_string()));
    }

    let Some(expected) = object.get("sha256").and_then(JsonValue::as_str) else {
        return Ok(Some("reference artifact missing sha256".to_string()));
    };

    let hashed = prefix
        .map(|root| root.join("lib/libtorch.so"))
        .filter(|file| file.is_file())
        .unwrap_or_else(|| path.to_path_buf());

    match file_sha256(&hashed) {
        Ok(actual) if actual == expected => Ok(None),
        Ok(_) => Ok(Some("reference artifact checksum mismatch".to_string())),
        Err(error) => Ok(Some(error.message().to_string())),
    }
}

/// Hashes a file with bounded buffering and returns its lowercase SHA-256 digest.
pub fn file_sha256(path: &Path) -> Result<String, ValidationError> {
    let failure =
        |error: std::io::Error| ValidationError::codec(format!("hash {}: {error}", path.display()));
    let mut file = fs::File::open(path).map_err(failure)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 64 << 10];

    loop {
        let count = match file.read(&mut buffer) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(failure(error)),
        };
        if count == 0 {
            break;
        }

        hasher.update(&buffer[..count]);
    }

    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

#[cfg(test)]
mod tests;
