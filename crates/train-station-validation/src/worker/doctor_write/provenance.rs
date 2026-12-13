use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::EngineStatus;
use crate::ValidationError;
use crate::report::bundle::io_error;
use crate::report::{JsonNumber, JsonValue};

pub(super) fn provenance_manifest(root: &std::path::Path) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("created_at", JsonValue::String(utc_now())),
        ("design_revision", JsonValue::String("1.0.0".to_string())),
        ("protocol_version", JsonValue::String("1".to_string())),
        (
            "fixture_format_version",
            JsonValue::String(crate::fixture::FIXTURE_FORMAT_VERSION.to_string()),
        ),
        (
            "controller",
            hashed_artifact(root, "controller", "controller.txt")?,
        ),
        ("hardware_id", JsonValue::String("local".to_string())),
        ("environment", environment_obj(root)?),
        (
            "engines",
            JsonValue::Array(vec![
                engine_obj(EngineSpec {
                    root,
                    engine_id: "candidate",
                    role: "candidate",
                    reference: false,
                })?,
                engine_obj(EngineSpec {
                    root,
                    engine_id: "libtorch",
                    role: "reference",
                    reference: true,
                })?,
            ]),
        ),
        ("profiles", JsonValue::Array(vec![profile_obj(root)?])),
        (
            "correctness_ledger",
            hashed_artifact(root, "ledger", "doctor-ledger.txt")?,
        ),
        (
            "benchmark_schedule",
            hashed_artifact(root, "schedule", "doctor-schedule.txt")?,
        ),
        (
            "doctor_evidence",
            hashed_artifact(root, "doctor-setup", "doctor-setup.json")?,
        ),
        ("artifact_stores", JsonValue::Array(vec![])),
        ("validation_sources", JsonValue::Array(vec![])),
    ])
}

pub(super) struct EngineSpec<'a> {
    root: &'a std::path::Path,
    engine_id: &'a str,
    role: &'a str,
    reference: bool,
}

pub(super) fn engine_obj(spec: EngineSpec<'_>) -> Result<JsonValue, ValidationError> {
    let declared = spec.root.join("doctor-libtorch-build.txt");
    let mut fields = vec![
        ("engine_id", JsonValue::String(spec.engine_id.to_string())),
        ("role", JsonValue::String(spec.role.to_string())),
        ("name", JsonValue::String(spec.engine_id.to_string())),
        (
            "version",
            JsonValue::String(if spec.reference {
                crate::worker::reference_provenance::recorded_field(&declared, "package_version")?
            } else {
                "0.4.0".to_string()
            }),
        ),
        ("mode", JsonValue::String("eager".to_string())),
        ("release_build", JsonValue::Bool(false)),
        (
            "source_revision",
            JsonValue::String(if spec.reference {
                crate::worker::reference_provenance::recorded_field(&declared, "source_revision")?
            } else {
                "workspace".to_string()
            }),
        ),
        (
            "executable",
            if spec.reference {
                hashed_artifact(spec.root, "reference-exe", "doctor-reference-exe.txt")?
            } else {
                hashed_artifact(spec.root, "exe", "doctor-exe.txt")?
            },
        ),
        (
            "build_manifest",
            if spec.reference {
                hashed_artifact(spec.root, "libtorch-build", "doctor-libtorch-build.txt")?
            } else {
                hashed_artifact(spec.root, "build", "doctor-build.txt")?
            },
        ),
        (
            "capabilities",
            hashed_artifact(spec.root, "caps", "doctor-caps.txt")?,
        ),
        (
            "linkage_evidence",
            hashed_artifact(spec.root, "link", "doctor-link.txt")?,
        ),
        (
            "settings",
            if spec.reference {
                crate::worker::reference_provenance::settings()?
            } else {
                JsonValue::object(Vec::new())?
            },
        ),
    ];

    if spec.reference {
        fields.push((
            "reference_distribution",
            hashed_artifact(spec.root, "libtorch", "doctor-libtorch.txt")?,
        ));
    }

    JsonValue::pairs(&fields)
}

pub(super) fn environment_obj(root: &std::path::Path) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        (
            "operating_system",
            JsonValue::String(std::env::consts::OS.to_string()),
        ),
        (
            "architecture",
            JsonValue::String(std::env::consts::ARCH.to_string()),
        ),
        ("cpu", JsonValue::String(std::env::consts::ARCH.to_string())),
        (
            "devices",
            JsonValue::Array(vec![JsonValue::String("cpu".to_string())]),
        ),
        ("controls", JsonValue::object(Vec::new())?),
        ("details", hashed_artifact(root, "env", "doctor-env.txt")?),
    ])
}

pub(super) fn profile_obj(root: &std::path::Path) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("profile_id", JsonValue::String("doctor".to_string())),
        ("math_mode", JsonValue::String("strict".to_string())),
        ("precision", JsonValue::String("f32".to_string())),
        ("gradient_mode", JsonValue::String("no_grad".to_string())),
        ("threads", threads_settings()?),
        (
            "configuration",
            hashed_artifact(root, "profile", "doctor-profile.txt")?,
        ),
        (
            "comparison_policy",
            hashed_artifact(root, "compare", "doctor-compare.txt")?,
        ),
        (
            "sampling_policy",
            hashed_artifact(root, "sample", "doctor-sample.txt")?,
        ),
        (
            "performance_policy",
            JsonValue::String("report_only".to_string()),
        ),
    ])
}

pub(super) fn hashed_artifact(
    root: &std::path::Path,
    id: &str,
    relative: &str,
) -> Result<JsonValue, ValidationError> {
    let path = root.join(relative);
    let metadata = fs::metadata(&path).map_err(io_error)?;
    let length =
        i64::try_from(metadata.len()).map_err(|error| io_error(std::io::Error::other(error)))?;
    let digest = crate::worker::file_sha256(&path)?;

    let format = if relative.ends_with(".json") {
        "json"
    } else {
        "txt"
    };

    JsonValue::pairs(&[
        ("artifact_id", JsonValue::String(id.to_string())),
        ("path", JsonValue::String(relative.to_string())),
        ("format", JsonValue::String(format.to_string())),
        (
            "byte_length",
            JsonValue::Number(JsonNumber::integer(length)?),
        ),
        ("sha256", JsonValue::String(digest)),
    ])
}

pub(super) fn environment_text() -> String {
    let profile = train_station::runtime::HardwareProfile::detect();
    let quota = profile.quota();

    let period = match quota.period_micros() {
        Some(period) => period.to_string(),
        None => "unknown".to_string(),
    };
    let quota_text = if quota.provenance() == train_station::runtime::FactProvenance::Unknown {
        "unknown".to_string()
    } else if quota.is_unlimited() {
        "max".to_string()
    } else {
        quota
            .max_micros()
            .map(|max| max.to_string())
            .unwrap_or_else(|| "unknown".to_string())
    };
    let physical = profile
        .physical_core_count()
        .map(|count| count.to_string())
        .unwrap_or_else(|| "unknown".to_string());

    format!(
        "os={}\narch={}\nallowed_cpus={}\nlogical_processors={}\nphysical_cores={physical}\npinning={}\npinning_provenance={}\nquota={quota_text}\nquota_period_micros={period}\ncpu_ids_known={}\ntopology_known={}\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        profile.diagnostic_cpus(),
        profile.logical_processor_count(),
        profile.pinning().as_str(),
        profile.pinning_provenance().as_str(),
        profile.cpu_ids_known(),
        profile.topology_known(),
    )
}

pub(super) fn threads_settings() -> Result<JsonValue, ValidationError> {
    let profile = train_station::runtime::HardwareProfile::detect();
    let quota = profile.quota();

    let physical = match profile.physical_core_count() {
        Some(count) => JsonValue::Number(JsonNumber::integer(i64::from(count))?),
        None => JsonValue::String("unknown".to_string()),
    };
    let quota_value = if quota.provenance() == train_station::runtime::FactProvenance::Unknown {
        JsonValue::String("unknown".to_string())
    } else if quota.is_unlimited() {
        JsonValue::String("max".to_string())
    } else if let Some(max) = quota.max_micros() {
        JsonValue::Number(JsonNumber::integer(i64::try_from(max).unwrap_or(i64::MAX))?)
    } else {
        JsonValue::String("unknown".to_string())
    };

    JsonValue::pairs(&[
        ("allowed_cpus", JsonValue::String(profile.diagnostic_cpus())),
        (
            "logical_processors",
            JsonValue::Number(JsonNumber::integer(i64::from(
                profile.logical_processor_count(),
            ))?),
        ),
        ("physical_cores", physical),
        (
            "pinning",
            JsonValue::String(profile.pinning().as_str().to_string()),
        ),
        (
            "pinning_provenance",
            JsonValue::String(profile.pinning_provenance().as_str().to_string()),
        ),
        ("quota", quota_value),
        ("cpu_ids_known", JsonValue::Bool(profile.cpu_ids_known())),
    ])
}

pub(super) fn persist(root: &Path, name: &str, bytes: &[u8]) -> Result<(), ValidationError> {
    let path = root.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }

    fs::write(path, bytes).map_err(io_error)
}

pub(super) fn persist_inspect(
    root: &Path,
    relative: &str,
    source: &Path,
) -> Result<(), ValidationError> {
    let digest = if source.is_file() {
        crate::worker::file_sha256(source)?
    } else {
        "missing".to_string()
    };
    let length = source.metadata().map(|meta| meta.len()).unwrap_or(0);
    let body = format!(
        "path={}\nsha256={digest}\nbyte_length={length}\n",
        source.display()
    );
    persist(root, relative, body.as_bytes())
}

pub(super) fn libtorch_cmake() -> PathBuf {
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = crate_root
        .join("../..")
        .join("libtorch/libtorch/share/cmake/Torch/TorchConfig.cmake");
    let cwd = PathBuf::from("libtorch/libtorch/share/cmake/Torch/TorchConfig.cmake");

    [workspace, cwd]
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("libtorch/libtorch/share/cmake/Torch/TorchConfig.cmake"))
}

pub(super) fn schema_status(status: EngineStatus) -> &'static str {
    match status {
        EngineStatus::Pass => "pass",
        EngineStatus::Unsupported => "unsupported",
        EngineStatus::HarnessError => "harness_error",
        EngineStatus::Incomplete => "skipped",
    }
}

pub(super) fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|item| item.as_secs())
        .unwrap_or(0);
    civil(secs)
}

pub(super) fn civil(secs: u64) -> String {
    let days = secs / 86400;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let (year, month, day) = ymd(days);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub(super) fn ymd(days: u64) -> (i32, u32, u32) {
    let mut serial = days as i64 + 719_468;
    let era = if serial >= 0 {
        serial
    } else {
        serial - 146_096
    } / 146_097;
    let day_of_era = (serial - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    serial = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };

    if month <= 2 {
        serial += 1;
    }

    (serial as i32, month as u32, day as u32)
}
