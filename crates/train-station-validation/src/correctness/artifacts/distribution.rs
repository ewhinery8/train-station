//! Immutable distribution provenance captured once, then referenced without rehashing.
use std::path::{Path, PathBuf};

use super::ArtifactBinder;
use crate::report::bundle::io_error;
use crate::report::{JsonNumber, JsonValue};
use crate::{ValidationError, ValidationErrorKind};
impl ArtifactBinder {
    pub(super) fn capture_distribution(&self) -> Result<(), ValidationError> {
        let archive = std::env::var_os("TRAIN_STATION_REFERENCE_ARCHIVE").ok_or_else(|| ValidationError::new(ValidationErrorKind::Setup, "reference provenance requires TRAIN_STATION_REFERENCE_ARCHIVE (immutable distribution archive or installed-distribution snapshot)"))?;
        self.inspect(
            ("libtorch-archive", "engines/libtorch-archive.txt"),
            Path::new(&archive),
        )?;

        for (id, library) in [
            ("libtorch-cpu", "libtorch_cpu.so"),
            ("libtorch-core", "libtorch.so"),
            ("libtorch-c10", "libc10.so"),
        ] {
            self.inspect(
                (id, &format!("engines/{id}.txt")),
                &crate::worker::reference_provenance::prefix()
                    .join("lib")
                    .join(library),
            )?;
        }

        Ok(())
    }

    pub(in crate::correctness) fn distribution(&self) -> Result<JsonValue, ValidationError> {
        let (path, hash, length) = self.distribution_record()?;
        JsonValue::pairs(&[
            (
                "artifact_id",
                JsonValue::String("libtorch-distribution-archive".into()),
            ),
            (
                "path",
                JsonValue::String(
                    path.file_name()
                        .expect("captured file")
                        .to_string_lossy()
                        .into_owned(),
                ),
            ),
            ("format", JsonValue::String("archive".into())),
            (
                "byte_length",
                JsonValue::Number(JsonNumber::integer(length)?),
            ),
            ("sha256", JsonValue::String(hash)),
            (
                "store_id",
                JsonValue::String("reference-distribution".into()),
            ),
        ])
    }

    pub(in crate::correctness) fn distribution_store(&self) -> Result<JsonValue, ValidationError> {
        let (path, _, _) = self.distribution_record()?;
        JsonValue::pairs(&[
            (
                "store_id",
                JsonValue::String("reference-distribution".into()),
            ),
            (
                "location",
                JsonValue::String(
                    path.parent()
                        .expect("captured archive parent")
                        .to_string_lossy()
                        .into_owned(),
                ),
            ),
            ("read_only", JsonValue::Bool(true)),
        ])
    }

    fn distribution_record(&self) -> Result<(PathBuf, String, i64), ValidationError> {
        let bytes = crate::report::bundle::read_bounded(
            &self.root.join("engines/libtorch-archive.txt"),
            16384,
        )?;
        let body = std::str::from_utf8(&bytes).map_err(|_| {
            ValidationError::new(
                ValidationErrorKind::Parse,
                "distribution record is not UTF8",
            )
        })?;

        let field = |name| {
            body.lines()
                .find_map(|line| line.strip_prefix(name))
                .ok_or_else(|| {
                    ValidationError::new(
                        ValidationErrorKind::Parse,
                        "distribution identity incomplete",
                    )
                })
        };

        let path = PathBuf::from(field("path=")?);
        let hash = field("sha256=")?.to_string();
        let length = field("byte_length=")?
            .parse()
            .map_err(|error| io_error(std::io::Error::other(error)))?;

        Ok((path, hash, length))
    }
}

impl ArtifactBinder {
    pub(in crate::correctness) fn distribution_artifacts(
        &self,
    ) -> Result<Vec<JsonValue>, ValidationError> {
        [
            "libtorch-archive",
            "libtorch-cpu",
            "libtorch-core",
            "libtorch-c10",
        ]
        .into_iter()
        .map(|name| self.existing((name, &format!("engines/{name}.txt"), "txt")))
        .collect()
    }
}
