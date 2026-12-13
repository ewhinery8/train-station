//! Installed packaging declarations and separately scoped optional linkage audits.

use std::fs;
use std::path::{Path, PathBuf};

use crate::report::{JsonValue, parse_json};
use crate::worker::file_sha256;
use crate::{ValidationError, ValidationErrorKind};

const AUDIT_NAME: &str = "engines/libtorch-linkage.json";
const AUDIT_ENV: &str = "TS_VALIDATION_REFERENCE_LINKAGE_EVIDENCE";

/// The installed LibTorch prefix; a test may substitute a fixture tree for its own thread.
pub(crate) fn prefix() -> PathBuf {
    #[cfg(test)]
    if let Some(prefix) = tests::fixture_prefix() {
        return prefix;
    }

    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../libtorch/libtorch")
}

pub(crate) fn build_record() -> Result<String, ValidationError> {
    let prefix = prefix();
    let mut text = format!(
        "source_revision={}\npackage_version={}\nsource_revision_kind=installed-packaging-declaration\n",
        declaration(&prefix.join("build-hash"))?,
        declaration(&prefix.join("build-version"))?
    );
    for (name, relative) in [("revision", "build-hash"), ("version", "build-version")] {
        let path = prefix.join(relative).canonicalize().map_err(setup_error)?;
        text.push_str(&format!(
            "{name}_file={}\n{name}_sha256={}\n",
            path.display(),
            file_sha256(&path)?
        ));
    }
    Ok(text)
}

pub(crate) fn recorded_field(path: &Path, name: &str) -> Result<String, ValidationError> {
    let body = fs::read_to_string(path).map_err(setup_error)?;
    field(&body, name).map(str::to_string)
}

pub(crate) fn verify_build_record(body: &str) -> Result<(), ValidationError> {
    for (name, relative, value) in [
        ("revision", "build-hash", "source_revision"),
        ("version", "build-version", "package_version"),
    ] {
        let recorded = PathBuf::from(field(body, &format!("{name}_file"))?);
        let expected = prefix()
            .join(relative)
            .canonicalize()
            .map_err(setup_error)?;
        if recorded.canonicalize().map_err(setup_error)? != expected
            || file_sha256(&expected)? != field(body, &format!("{name}_sha256"))?
            || declaration(&expected)? != field(body, value)?
        {
            return Err(error(
                "installed LibTorch build declaration changed since validation",
            ));
        }
    }
    Ok(())
}

pub(crate) fn settings() -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        (
            "source_revision_kind",
            string("installed-packaging-declaration"),
        ),
        ("requested_math_mode", string("strict")),
        ("effective_math_mode", string("aten-default")),
        ("strict_descriptor_enforced", JsonValue::Bool(false)),
        ("dtype", string("CPU Float32 and Bool")),
        (
            "approximate_math",
            string(
                "ATen CPU scalar specializations and SLEEF approximate math; not exact-real oracle",
            ),
        ),
        (
            "timed_floating_environment",
            string("unobserved; non-timed audit probe does not establish timed worker state"),
        ),
        (
            "actual_timed_child_linkage",
            string("unavailable; audit linkage belongs to its named non-timed probe"),
        ),
    ])
}

/// Capture supplied evidence only outside operator clocks; a stale supplied audit fails.
pub(crate) fn capture_optional(root: &Path, shim_record: &str) -> Result<String, ValidationError> {
    let Some(source) = std::env::var_os(AUDIT_ENV) else {
        return Ok(unavailable_note());
    };
    capture(root, Path::new(&source), shim_record)
}

fn capture(root: &Path, source: &Path, shim_record: &str) -> Result<String, ValidationError> {
    let bytes = fs::read(source).map_err(setup_error)?;
    verify_audit(&bytes, shim_record)?;
    fs::create_dir_all(root.join("engines")).map_err(setup_error)?;
    let destination = root.join(AUDIT_NAME);
    fs::write(&destination, bytes).map_err(setup_error)?;
    Ok(audit_note(&file_sha256(&destination)?))
}

/// Benchmark publication revalidates the run-owned audit, not the environment's new input.
pub(crate) fn copy_optional(
    source: &Path,
    destination: &Path,
    shim_record: &str,
) -> Result<String, ValidationError> {
    let linkage = fs::read_to_string(source.join("linkage.txt")).map_err(setup_error)?;
    if !linkage
        .lines()
        .any(|line| line == format!("reference_linkage_evidence={AUDIT_NAME}"))
    {
        return Ok(unavailable_note());
    }
    let path = source.join(AUDIT_NAME);
    let expected = field(&linkage, "reference_linkage_evidence_sha256")?;
    if file_sha256(&path)? != expected {
        return Err(error(
            "supplied LibTorch audit bytes changed since validation",
        ));
    }
    capture(destination, &path, shim_record)
}

fn audit_note(digest: &str) -> String {
    format!(
        "reference_linkage_evidence={AUDIT_NAME}\nreference_linkage_evidence_sha256={digest}\nreference_linkage_scope=ldd expected resolution with verified readable library file identities and separately observed non-timed private probe; probe maps are snapshot evidence, not timed-child observations\nactual_timed_child_linkage=unavailable\nrequested_math_mode=strict; effective_math_mode=aten-default; strict_descriptor_enforced=false\n"
    )
}

fn unavailable_note() -> String {
    "reference_linkage_evidence=unavailable\nreference_linkage_reason=optional audit evidence was not supplied\nactual_timed_child_linkage=unavailable\nrequested_math_mode=strict; effective_math_mode=aten-default; strict_descriptor_enforced=false\n".into()
}

fn verify_audit(bytes: &[u8], shim_record: &str) -> Result<(), ValidationError> {
    let audit = parse_json(bytes).map_err(|failure| error(failure.to_string()))?;
    let shim = member(&audit, "shim")?;
    let expected = PathBuf::from(field(shim_record, "path")?);
    verify_identity(shim, &expected)?;
    if text(member(shim, "sha256")?)? != field(shim_record, "sha256")? {
        return Err(error("supplied audit shim differs from the fresh cohort"));
    }
    let metadata = member(&audit, "installed_metadata")?;
    for relative in [
        "build-hash",
        "build-version",
        "include/torch/headeronly/version.h",
        "share/cmake/Torch/TorchConfig.cmake",
        "include/ATen/Config.h",
    ] {
        verify_identity(member(metadata, relative)?, &prefix().join(relative))?;
    }
    if text(member(&audit, "installed_build_hash")?)? != declaration(&prefix().join("build-hash"))?
        || text(member(&audit, "installed_build_version")?)?
            != declaration(&prefix().join("build-version"))?
    {
        return Err(error(
            "supplied audit build declaration differs from the fresh cohort",
        ));
    }
    // These distinct evidence scopes are preserved verbatim, never merged into live-worker facts.
    for name in [
        "expected_linkage_method",
        "observed_non_timed_probe_linkage",
        "actual_timed_child_linkage",
        "resolved_linked_libraries",
    ] {
        member(&audit, name)?;
    }
    if member(member(&audit, "actual_timed_child_linkage")?, "available")?.as_bool() != Some(false)
    {
        return Err(error(
            "supplied audit must not claim observation of this timed child",
        ));
    }
    let libraries = member(&audit, "resolved_linked_libraries")?
        .as_array()
        .ok_or_else(|| error("required resolved library identities must be an array"))?;
    for library in libraries {
        let path = PathBuf::from(text(member(library, "path")?)?);
        verify_identity(library, &path)?;
    }
    Ok(())
}

fn verify_identity(value: &JsonValue, expected: &Path) -> Result<(), ValidationError> {
    let recorded = PathBuf::from(text(member(value, "path")?)?);
    let expected = expected.canonicalize().map_err(setup_error)?;
    let length = member(value, "bytes")?
        .as_number()
        .and_then(|number| number.as_integer());
    if recorded.canonicalize().map_err(setup_error)? != expected
        || file_sha256(&expected)? != text(member(value, "sha256")?)?
        || length.and_then(|length| u64::try_from(length).ok())
            != Some(expected.metadata().map_err(setup_error)?.len())
    {
        return Err(error(format!(
            "supplied LibTorch audit identity mismatch for {}",
            expected.display()
        )));
    }
    Ok(())
}

fn declaration(path: &Path) -> Result<String, ValidationError> {
    let value = fs::read_to_string(path)
        .map_err(setup_error)?
        .trim()
        .to_string();
    if value.is_empty() {
        return Err(error(format!(
            "empty LibTorch packaging declaration {}",
            path.display()
        )));
    }
    Ok(value)
}

fn field<'a>(body: &'a str, name: &str) -> Result<&'a str, ValidationError> {
    body.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| error(format!("required provenance field {name} absent")))
}

fn member<'a>(value: &'a JsonValue, name: &str) -> Result<&'a JsonValue, ValidationError> {
    value
        .as_object()
        .and_then(|object| object.get(name))
        .ok_or_else(|| error(format!("required audit field {name} absent")))
}

fn text(value: &JsonValue) -> Result<&str, ValidationError> {
    value
        .as_str()
        .ok_or_else(|| error("required audit text field has wrong type"))
}

fn string(value: &str) -> JsonValue {
    JsonValue::String(value.into())
}

fn error(message: impl Into<String>) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, message)
}

fn setup_error(failure: impl std::fmt::Display) -> ValidationError {
    error(failure.to_string())
}

#[cfg(test)]
pub(crate) mod tests;

/// Checks the actual child mapping against captured, checksummed library paths.
pub(crate) fn verify_loaded(
    worker: &super::IsolatedWorker,
    directory: &Path,
) -> Result<(), ValidationError> {
    let maps = worker.loader_maps()?;
    for name in ["shim", "libtorch-cpu", "libtorch-core", "libtorch-c10"] {
        let path = recorded_field(&directory.join(format!("engines/{name}.txt")), "path")?;
        let expected = PathBuf::from(path).canonicalize().map_err(setup_error)?;
        let loaded = maps.lines().any(|line| {
            let mut remaining = line;
            for _ in 0..5 {
                remaining = remaining.trim_start();
                let Some(end) = remaining.find(char::is_whitespace) else {
                    return false;
                };
                remaining = &remaining[end..];
            }
            remaining.trim_start() == expected.to_string_lossy()
        });
        if !loaded {
            return Err(error(format!(
                "environment mismatch: child did not load declared library {}",
                expected.display()
            )));
        }
    }
    Ok(())
}
