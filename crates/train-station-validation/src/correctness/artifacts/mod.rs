//! Immutable run-directory artifacts with verified lengths and SHA-256 digests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use train_station::CpuFeatures;

use crate::report::bundle::io_error;
use crate::report::{JsonNumber, JsonValue};
use crate::worker::file_sha256;
use crate::{ValidationError, ValidationErrorKind};

mod distribution;

pub(super) struct ArtifactBinder {
    root: PathBuf,
}

impl ArtifactBinder {
    pub(super) fn new(root: PathBuf) -> Result<Self, ValidationError> {
        fs::create_dir_all(&root).map_err(io_error)?;
        Ok(Self { root })
    }

    #[inline]
    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) fn write(
        &self,
        names: (&str, &str, &str),
        bytes: &[u8],
    ) -> Result<JsonValue, ValidationError> {
        let (_, relative, _) = names;
        let path = self.root.join(relative);

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(io_error)?;
        }
        fs::write(&path, bytes).map_err(io_error)?;

        self.existing(names)
    }

    pub(super) fn existing(&self, names: (&str, &str, &str)) -> Result<JsonValue, ValidationError> {
        let (id, relative, format) = names;
        let path = self.root.join(relative);
        let metadata = fs::metadata(&path).map_err(io_error)?;
        let length = i64::try_from(metadata.len())
            .map_err(|error| io_error(std::io::Error::other(error)))?;
        let digest = file_sha256(&path)?;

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

    pub(super) fn inspect(
        &self,
        names: (&str, &str),
        source: &Path,
    ) -> Result<JsonValue, ValidationError> {
        let (id, relative) = names;
        let source = source.canonicalize().map_err(io_error)?;
        let length = source
            .metadata()
            .map_err(|error| {
                ValidationError::new(
                    ValidationErrorKind::Setup,
                    format!("required {id} artifact {}: {error}", source.display()),
                )
            })?
            .len();
        let digest = file_sha256(&source)?;
        let body = format!(
            "path={}\nsha256={digest}\nbyte_length={length}\n",
            source.display()
        );

        self.write((id, relative, "txt"), body.as_bytes())
    }

    pub(super) fn provision(
        &self,
        spec: (&str, bool, &str),
        binaries: (&Path, Option<&Path>),
    ) -> Result<(), ValidationError> {
        let (profile_id, oracle_complete, ledger) = spec;
        let (candidate, reference) = binaries;
        let source = source_identity();
        let shim = shim_identity(reference.is_some())?;
        let libtorch = libtorch_cmake();
        let libtorch_version = libtorch_version()?;
        let libtorch_build = crate::worker::reference_provenance::build_record()?;
        let audited_linkage =
            crate::worker::reference_provenance::capture_optional(&self.root, &shim)?;
        let features = CpuFeatures::detect();
        let isa = isa_line(&features);

        self.write(("schedule", "schedule.txt", "txt"), b"none\n")?;
        self.write(
            ("controller", "controller.txt", "txt"),
            format!(
                "train-station-validate\nprofile={profile_id}\nrelease_build={}\n",
                !cfg!(debug_assertions)
            )
            .as_bytes(),
        )?;
        self.write(
            ("env", "environment.txt", "txt"),
            format!(
                "os={}\narch={}\nisa={isa}\navx2={}\nfma={}\navx512f={}\n",
                std::env::consts::OS,
                std::env::consts::ARCH,
                features.avx2(),
                features.fma(),
                features.avx512f(),
            )
            .as_bytes(),
        )?;
        self.write(
            ("profile", "profile.txt", "txt"),
            format!("profile_id={profile_id}\n").as_bytes(),
        )?;
        self.write(
            ("compare", "comparison-policy.txt", "txt"),
            b"id=f32-ieee|f32-strict|bool-exact per family via value_policy\n",
        )?;
        self.write(("sample", "sampling-policy.txt", "txt"), b"none\n")?;
        self.write(("ledger", "ledger.txt", "txt"), ledger.as_bytes())?;
        self.write(
            ("doctor", "doctor.txt", "txt"),
            format!("oracle_complete={oracle_complete}\n").as_bytes(),
        )?;
        self.write(
            ("build", "build.txt", "txt"),
            format!(
                "source_revision={}\ndirty_digest={}\ncompiler={}\nprofile={}\nopt_level={}\ndebug_assertions={}\nrustflags={}\n",
                source.revision,
                source.dirty_digest,
                env!("TS_BUILD_RUSTC_VERSION"),
                env!("TS_BUILD_PROFILE"),
                env!("TS_BUILD_OPT_LEVEL"),
                cfg!(debug_assertions),
                env!("TS_BUILD_RUSTFLAGS"),
            )
            .as_bytes(),
        )?;
        self.write(
            ("caps", "capabilities.txt", "txt"),
            format!("dtype=f32,bool device=cpu isa={isa}\n").as_bytes(),
        )?;
        self.write(
            ("link", "linkage.txt", "txt"),
            format!(
                "stdio isolated workers\nnative_shim={shim}libtorch_version={libtorch_version}{audited_linkage}"
            )
            .as_bytes(),
        )?;

        self.inspect(("candidate-exe", "engines/candidate.txt"), candidate)?;
        if let Some(reference) = reference {
            self.inspect(("reference-exe", "engines/reference.txt"), reference)?;
        } else {
            self.write(
                ("reference-exe", "engines/reference.txt", "txt"),
                b"reference oracle unavailable\n",
            )?;
        }
        self.inspect(("libtorch", "engines/libtorch.txt"), &libtorch)?;
        if reference.is_some() {
            self.capture_distribution()?;
        }
        self.write(
            ("libtorch-version", "engines/libtorch-version.txt", "txt"),
            libtorch_version.as_bytes(),
        )?;
        self.write(("shim", "engines/shim.txt", "txt"), shim.as_bytes())?;
        self.write(
            ("libtorch-build", "engines/libtorch-build.txt", "txt"),
            libtorch_build.as_bytes(),
        )?;

        Ok(())
    }
}

struct SourceIdentity {
    revision: String,
    dirty_digest: String,
}

fn source_identity() -> SourceIdentity {
    let root = source_root();
    SourceIdentity {
        revision: head_revision(&root),
        dirty_digest: dirty_digest(&root),
    }
}

fn source_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn head_revision(root: &Path) -> String {
    git_output(root, &["rev-parse", "HEAD"])
        .map(|bytes| String::from_utf8_lossy(&bytes).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// FNV-1a 64 over `git diff HEAD --binary` plus every untracked, unignored
/// source input's path and content (excluding unrelated historical evidence). Stable across processes; `clean` when both are empty.
fn dirty_digest(root: &Path) -> String {
    let diff = git_output(
        root,
        &[
            "diff",
            "HEAD",
            "--binary",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "rust-toolchain.toml",
            "src",
            "crates",
            "examples",
            ".cargo",
        ],
    )
    .unwrap_or_default();
    let untracked = git_output(
        root,
        &[
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "rust-toolchain.toml",
            "src",
            "crates",
            "examples",
            ".cargo",
        ],
    )
    .unwrap_or_default();

    if diff.is_empty() && untracked.is_empty() {
        return "clean".to_string();
    }

    let mut hash = Fnv1a::new();
    hash.write(&diff);

    for name in untracked
        .split(|byte| *byte == 0)
        .filter(|name| !name.is_empty())
    {
        hash.write(name);
        hash.write(&[0]);
        let path = root.join(String::from_utf8_lossy(name).as_ref());
        hash.write(&fs::read(&path).unwrap_or_default());
    }

    format!("fnv1a64:{:016x}", hash.0)
}

struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// Git HEAD recorded into the run directory; falls back to `"unknown"`.
pub(super) fn recorded_revision() -> String {
    head_revision(&source_root())
}

fn git_output(root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

fn isa_line(features: &CpuFeatures) -> String {
    let mut parts = Vec::new();
    if features.sse2() {
        parts.push("sse2");
    }
    if features.avx2() {
        parts.push("avx2");
    }
    if features.fma() {
        parts.push("fma");
    }
    if features.avx512f() {
        parts.push("avx512f");
    }

    if parts.is_empty() {
        "scalar".to_string()
    } else {
        parts.join("+")
    }
}

fn libtorch_cmake() -> PathBuf {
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

fn libtorch_version() -> Result<String, ValidationError> {
    let prefix = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../libtorch/libtorch");
    let header = prefix.join("include/torch/headeronly/version.h");
    let text = fs::read_to_string(&header).map_err(|error| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            format!(
                "required LibTorch version header {}: {error}",
                header.display()
            ),
        )
    })?;

    let parse = |suffix: &str| {
        text.lines().find_map(|line| {
            line.strip_prefix(&format!("#define TORCH_VERSION_{suffix} "))
                .and_then(|value| value.trim().parse::<u32>().ok())
        })
    };

    let (Some(major), Some(minor), Some(patch)) = (parse("MAJOR"), parse("MINOR"), parse("PATCH"))
    else {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            format!(
                "required LibTorch version macros missing in {}",
                header.display()
            ),
        ));
    };

    Ok(format!(
        "TORCH_VERSION={major}.{minor}.{patch}\nheader={}\nsha256={}\n",
        header.display(),
        file_sha256(&header)?
    ))
}

fn shim_identity(reference_required: bool) -> Result<String, ValidationError> {
    if !reference_required {
        return Ok("native reference unavailable\n".to_string());
    }

    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let library = "libtrain_station_reference.so";
    let mut candidates = Vec::new();
    if let Some(paths) = std::env::var_os("LD_LIBRARY_PATH") {
        candidates.extend(std::env::split_paths(&paths).map(|directory| directory.join(library)));
    }
    if let Some(directory) = std::env::var_os("TRAIN_STATION_REFERENCE_NATIVE_DIR") {
        candidates.push(PathBuf::from(directory).join(library));
    }
    candidates.push(
        crate_root
            .join("../../target/validation-native")
            .join(library),
    );
    candidates.push(crate_root.join("native/build").join(library));

    for path in candidates {
        if path.is_file() {
            let actual = path.canonicalize().map_err(io_error)?;
            let digest = file_sha256(&actual)?;
            let length = actual.metadata().map_err(io_error)?.len();
            return Ok(format!(
                "path={}\nsha256={digest}\nbyte_length={length}\n",
                actual.display()
            ));
        }
    }

    Err(ValidationError::new(
        ValidationErrorKind::Setup,
        "required native reference shim not found in LD_LIBRARY_PATH or configured build directory",
    ))
}

pub(super) fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|item| item.as_secs())
        .unwrap_or(0);
    civil(secs)
}

fn civil(secs: u64) -> String {
    let days = secs / 86400;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let (year, month, day) = ymd(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn ymd(days: u64) -> (i32, u32, u32) {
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
