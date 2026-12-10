//! Strict Python role provenance; the Reference handshake alone has no engine identity.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::ValidationError;
use crate::report::{JsonObject, JsonValue, parse_json_with};
use crate::worker::{ProtocolLimits, file_sha256};

use super::io_error;

pub(super) use super::python_receipts::{AdmissionIdentity, verify_admission};
pub(in crate::benchmark) use super::python_receipts::{TimedIdentity, verify_timing};

// Full-matrix receipts contain many small objects; decoded field and string capacities
// exceed the encoded document size. Keep both budgets local to this sidecar owner.
const PROVENANCE_LIMITS: ProtocolLimits =
    ProtocolLimits::new(16 * 1024 * 1024).with_max_decoded_alloc(64 * 1024 * 1024);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) struct RequestIdentity {
    pub(in crate::benchmark) case_id: String,
    pub(in crate::benchmark) request_sha256: String,
    pub(in crate::benchmark) fixture_sha256: String,
    pub(in crate::benchmark) outcome_sha256: String,
    pub(in crate::benchmark) owner_calls: Vec<u32>,
    pub(in crate::benchmark) effective_workers: u32,
    pub(in crate::benchmark) executed_device: String,
}

pub(super) fn verify(
    provenance: &Path,
    (executable, adapter, resolved_workers): (&Path, &Path, u32),
    expected_requests: &[RequestIdentity],
) -> Result<(), ValidationError> {
    let devices: BTreeSet<_> = expected_requests
        .iter()
        .map(|request| request.executed_device.as_str())
        .collect();
    let executed_device = device(&devices);

    let value = verify_metadata(
        provenance,
        (executable, adapter, resolved_workers),
        (false, executed_device),
    )?;
    let record = object(&value)?;

    if !array(record, "admissions")?.is_empty() {
        return Err(invalid("Python proof has unrelated admission records"));
    }

    verify_requests(record, expected_requests)
}

pub(super) fn verify_metadata(
    provenance: &Path,
    (executable, adapter, resolved_workers): (&Path, &Path, u32),
    (timing_eligible, executed_device): (bool, &str),
) -> Result<JsonValue, ValidationError> {
    let value = read_provenance(provenance)?;
    let record = object(&value)?;

    closed(
        record,
        &[
            "schema",
            "engine_id",
            "mode",
            "timing_eligible",
            "terminal",
            "resolved_worker_budget",
            "python",
            "adapter",
            "protocol",
            "recipe_sources",
            "torch",
            "requests",
            "admissions",
        ],
    )?;

    for (key, expected) in [
        ("schema", "train-station-python-stdio-v1"),
        ("engine_id", "pytorch-python-eager"),
        ("mode", "eager"),
        (
            "terminal",
            "graceful-eof-all-requests-completed-and-retired",
        ),
    ] {
        if text(record, key)? != expected {
            return Err(invalid("Python engine or lifecycle differs"));
        }
    }

    if field(record, "timing_eligible")?.as_bool() != Some(timing_eligible)
        || integer(record, "resolved_worker_budget")? != i64::from(resolved_workers)
    {
        return Err(invalid("Python role timing eligibility or budget differs"));
    }

    let runtime = object(field(record, "python")?)?;
    closed(
        runtime,
        &["executable", "version", "implementation", "platform"],
    )?;
    identity(field(runtime, "executable")?, Some(executable))?;

    for key in ["version", "implementation", "platform"] {
        if text(runtime, key)?.is_empty() {
            return Err(invalid("Python runtime identity is empty"));
        }
    }

    identity(field(record, "adapter")?, Some(adapter))?;
    identity(
        field(record, "protocol")?,
        Some(&adapter.with_file_name("protocol.py")),
    )?;
    verify_sources(record, adapter)?;
    verify_torch(object(field(record, "torch")?)?, executed_device)?;

    Ok(value)
}

fn read_provenance(provenance: &Path) -> Result<JsonValue, ValidationError> {
    let bytes =
        crate::report::bundle::read_bounded(provenance, PROVENANCE_LIMITS.max_frame() as u64)?;
    parse_json_with(&bytes, PROVENANCE_LIMITS)
}

pub(super) fn device<'a>(devices: &BTreeSet<&'a str>) -> &'a str {
    if devices.is_empty() {
        "none"
    } else if devices.len() == 1 {
        devices.first().copied().expect("one request device")
    } else {
        "mixed"
    }
}

pub(in crate::benchmark) fn verify_sources(
    record: &JsonObject,
    adapter: &Path,
) -> Result<(), ValidationError> {
    let directory = adapter
        .parent()
        .ok_or_else(|| invalid("Python adapter has no directory"))?
        .canonicalize()
        .map_err(io_error)?;

    let mut names = BTreeSet::new();
    for source in array(record, "recipe_sources")? {
        let path = identity(source, None)?;
        if path.parent() != Some(directory.as_path()) || !names.insert(path.clone()) {
            return Err(invalid("Python recipe source path differs or repeats"));
        }
    }

    let required = [
        "wire.py",
        "recipes.py",
        "operations.py",
        "graph_probe.py",
        "practical.py",
        "memory_probe.py",
        "handoff_probe.py",
        "workloads.py",
        "prepared_mlp.py",
        "workload_packet.py",
        "workload_losses.py",
        "workload_recurrent.py",
        "workload_conv.py",
        "workload_attention.py",
        "timed_lifecycle.py",
        "timed_literal.py",
        "timed_wire.py",
        "iteration.py",
        "admission.py",
        "admission_recipes.py",
        "admission_graph.py",
        "functional_item.py",
        "historical_graph.py",
        "views.py",
        "construction.py",
        "adamw.py",
        "provenance.py",
        "lifecycle.py",
        "proof_wire.py",
        "stdio.py",
    ];

    if names.len() != required.len() {
        return Err(invalid("Python recipe source count differs"));
    }

    for required in required {
        if !names.contains(&directory.join(required)) {
            return Err(invalid("Python recipe source is missing"));
        }
    }

    Ok(())
}

fn verify_torch(torch: &JsonObject, executed_device: &str) -> Result<(), ValidationError> {
    closed(
        torch,
        &[
            "version",
            "source_revision",
            "distribution_version",
            "installed_record",
            "module",
            "extension",
            "build_config",
            "loaded_libraries",
            "loaded_libraries_method",
            "cuda_build",
            "cuda_available",
            "executed_device",
            "intraop_threads",
            "interop_threads",
        ],
    )?;

    if text(torch, "executed_device")? != executed_device
        || field(torch, "cuda_available")?.as_bool().is_none()
    {
        return Err(invalid("Python executed device or capability differs"));
    }

    if executed_device == "cuda:0"
        && (field(torch, "cuda_available")?.as_bool() != Some(true)
            || field(torch, "cuda_build")?
                .as_str()
                .is_none_or(str::is_empty))
    {
        return Err(invalid(
            "Python CUDA request lacks actual runtime capability",
        ));
    }

    for key in ["version", "distribution_version"] {
        if text(torch, key)? != "2.14.0+cu132" {
            return Err(invalid("Python pinned Torch version differs"));
        }
    }

    let revision = text(torch, "source_revision")?;
    if revision.len() != 40
        || !revision.bytes().all(|byte| byte.is_ascii_hexdigit())
        || text(torch, "build_config")?.is_empty()
        || integer(torch, "intraop_threads")? < 1
        || integer(torch, "interop_threads")? < 1
    {
        return Err(invalid("Python effective Torch configuration is missing"));
    }

    for key in ["installed_record", "module", "extension"] {
        identity(field(torch, key)?, None)?;
    }

    let libraries = array(torch, "loaded_libraries")?;
    if cfg!(target_os = "linux")
        && (text(torch, "loaded_libraries_method")? != "proc-self-maps" || libraries.is_empty())
    {
        return Err(invalid("Python loaded Torch libraries are missing"));
    }

    for library in libraries {
        identity(library, None)?;
    }

    Ok(())
}

fn verify_requests(
    record: &JsonObject,
    expected_requests: &[RequestIdentity],
) -> Result<(), ValidationError> {
    let requests = array(record, "requests")?;

    if requests.len() != expected_requests.len() {
        return Err(invalid("Python completed request count differs"));
    }

    for (request, expected) in requests.iter().zip(expected_requests) {
        let request = object(request)?;
        closed(
            request,
            &[
                "case_id",
                "request_sha256",
                "fixture_sha256",
                "outcome_sha256",
                "run_kind",
                "completed_calls",
                "effective_workers",
            ],
        )?;

        if text(request, "case_id")? != expected.case_id
            || text(request, "request_sha256")? != expected.request_sha256
            || text(request, "fixture_sha256")? != expected.fixture_sha256
            || text(request, "outcome_sha256")? != expected.outcome_sha256
            || integer(request, "run_kind")? != 3
            || integer(request, "effective_workers")? != i64::from(expected.effective_workers)
        {
            return Err(invalid("Python completed work identity differs"));
        }

        let observed = array(request, "completed_calls")?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>, _>>()?;

        if observed
            != expected
                .owner_calls
                .iter()
                .copied()
                .map(i64::from)
                .collect::<Vec<_>>()
        {
            return Err(invalid("Python completed owner calls differ"));
        }
    }
    Ok(())
}

fn identity(value: &JsonValue, expected: Option<&Path>) -> Result<PathBuf, ValidationError> {
    let record = object(value)?;
    closed(record, &["path", "bytes", "sha256"])?;

    let path = PathBuf::from(text(record, "path")?);
    let canonical = path.canonicalize().map_err(io_error)?;

    if canonical != path
        || expected.is_some_and(|expected| expected.canonicalize().ok().as_ref() != Some(&path))
        || file_sha256(&path)? != text(record, "sha256")?
        || std::fs::metadata(&path).map_err(io_error)?.len() != integer(record, "bytes")? as u64
    {
        return Err(invalid("Python artifact identity differs"));
    }

    Ok(path)
}

pub(super) fn object(value: &JsonValue) -> Result<&JsonObject, ValidationError> {
    value
        .as_object()
        .ok_or_else(|| invalid("Python provenance object expected"))
}
pub(super) fn field<'a>(
    object: &'a JsonObject,
    key: &str,
) -> Result<&'a JsonValue, ValidationError> {
    object
        .get(key)
        .ok_or_else(|| invalid("Python provenance field missing"))
}
pub(super) fn text<'a>(object: &'a JsonObject, key: &str) -> Result<&'a str, ValidationError> {
    field(object, key)?
        .as_str()
        .ok_or_else(|| invalid("Python provenance text expected"))
}
pub(super) fn array<'a>(
    object: &'a JsonObject,
    key: &str,
) -> Result<&'a [JsonValue], ValidationError> {
    field(object, key)?
        .as_array()
        .ok_or_else(|| invalid("Python provenance array expected"))
}
pub(super) fn number(value: &JsonValue) -> Result<i64, ValidationError> {
    value
        .as_number()
        .and_then(|number| number.as_integer())
        .ok_or_else(|| invalid("Python provenance integer expected"))
}
pub(super) fn integer(object: &JsonObject, key: &str) -> Result<i64, ValidationError> {
    number(field(object, key)?)
}
pub(super) fn closed(object: &JsonObject, keys: &[&str]) -> Result<(), ValidationError> {
    if object.fields().len() != keys.len()
        || object
            .fields()
            .iter()
            .any(|(key, _)| !keys.contains(&key.as_str()))
    {
        return Err(invalid("Python provenance fields differ"));
    }
    Ok(())
}
pub(super) fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;
