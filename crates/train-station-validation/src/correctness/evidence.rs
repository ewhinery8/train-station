//! Verify partial-run artifacts before writing the terminal completeness decision.
use std::path::Path;

use crate::ValidationError;
use crate::report::JsonValue;
use crate::report::bundle::Artifacts;
use crate::report::input::ReportReader;

pub(super) fn verify_artifacts(directory: &Path) -> Result<(), ValidationError> {
    let path = if directory.join("report.incomplete.jsonl").exists() {
        directory.join("report.incomplete.jsonl")
    } else {
        directory.join("report.jsonl")
    };
    let mut reader = ReportReader::open(&path)?;
    let mut artifacts = None;
    while let Some((record, _)) = reader.next()? {
        if artifacts.is_none() {
            let manifest = record
                .as_object()
                .and_then(|object| object.get("payload"))
                .and_then(JsonValue::as_object)
                .cloned()
                .unwrap_or(
                    JsonValue::pairs(&[("artifact_stores", JsonValue::Array(vec![]))])?
                        .as_object()
                        .expect("object")
                        .clone(),
                );
            artifacts = Some(Artifacts::new(directory, &manifest)?);
        }

        artifacts
            .as_mut()
            .expect("initialized artifacts")
            .audit(&record)?;
    }

    if artifacts.is_none() {
        return Err(ValidationError::setup("empty partial report"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
