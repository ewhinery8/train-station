//! Strict Python role provenance; the Reference handshake alone has no engine identity.

use std::path::{Path, PathBuf};

use crate::ValidationError;
use crate::report::{JsonObject, JsonValue, parse_json};
use crate::worker::file_sha256;

use super::{invalid, io_error};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct RequestIdentity {
    pub(super) case_id: String,
    pub(super) request_sha256: String,
    pub(super) fixture_sha256: String,
    pub(super) outcome_sha256: String,
    pub(super) owner_calls: Vec<u32>,
    pub(super) effective_workers: u32,
    pub(super) run_kind: u8,
    pub(super) completed_elements: u64,
}

pub(super) fn verify(
    provenance: &Path,
    (executable, adapter, resolved_workers): (&Path, &Path, u32),
    expected_requests: &[RequestIdentity],
) -> Result<(), ValidationError> {
    let bytes = crate::report::bundle::read_bounded(provenance, 16 * 1024 * 1024)?;
    let value = parse_json(&bytes)?;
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

    if field(record, "timing_eligible")?.as_bool() != Some(false)
        || integer(record, "resolved_worker_budget")? != i64::from(resolved_workers)
    {
        return Err(invalid("Python proof cannot be timing evidence"));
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
    crate::benchmark::preflight::python::verify_sources(record, adapter)?;

    if !array(record, "admissions")?.is_empty() {
        return Err(invalid("Python promotion proof has unrelated admissions"));
    }

    verify_torch(
        object(field(record, "torch")?)?,
        if expected_requests.is_empty() {
            "none"
        } else {
            "cpu"
        },
        resolved_workers,
    )?;

    verify_requests(record, expected_requests)
}

fn verify_torch(
    torch: &JsonObject,
    executed_device: &str,
    resolved_workers: u32,
) -> Result<(), ValidationError> {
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

    for key in ["version", "distribution_version"] {
        if text(torch, key)? != "2.14.0+cu132" {
            return Err(invalid("Python pinned Torch version differs"));
        }
    }

    let revision = text(torch, "source_revision")?;
    if revision.len() != 40
        || !revision.bytes().all(|byte| byte.is_ascii_hexdigit())
        || text(torch, "build_config")?.is_empty()
        || integer(torch, "intraop_threads")? != i64::from(resolved_workers)
        || integer(torch, "interop_threads")? != 1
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
                "completed_elements",
                "effective_workers",
            ],
        )?;

        if text(request, "case_id")? != expected.case_id
            || text(request, "request_sha256")? != expected.request_sha256
            || text(request, "fixture_sha256")? != expected.fixture_sha256
            || text(request, "outcome_sha256")? != expected.outcome_sha256
            || integer(request, "run_kind")? != i64::from(expected.run_kind)
            || integer(request, "completed_elements")? <= 0
            || u64::try_from(integer(request, "completed_elements")?).ok()
                != Some(expected.completed_elements)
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

fn object(value: &JsonValue) -> Result<&JsonObject, ValidationError> {
    value
        .as_object()
        .ok_or_else(|| invalid("Python provenance object expected"))
}
fn field<'a>(object: &'a JsonObject, key: &str) -> Result<&'a JsonValue, ValidationError> {
    object
        .get(key)
        .ok_or_else(|| invalid("Python provenance field missing"))
}
fn text<'a>(object: &'a JsonObject, key: &str) -> Result<&'a str, ValidationError> {
    field(object, key)?
        .as_str()
        .ok_or_else(|| invalid("Python provenance text expected"))
}
fn array<'a>(object: &'a JsonObject, key: &str) -> Result<&'a [JsonValue], ValidationError> {
    field(object, key)?
        .as_array()
        .ok_or_else(|| invalid("Python provenance array expected"))
}
fn number(value: &JsonValue) -> Result<i64, ValidationError> {
    value
        .as_number()
        .and_then(|number| number.as_integer())
        .ok_or_else(|| invalid("Python provenance integer expected"))
}
fn integer(object: &JsonObject, key: &str) -> Result<i64, ValidationError> {
    number(field(object, key)?)
}
fn closed(object: &JsonObject, keys: &[&str]) -> Result<(), ValidationError> {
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
