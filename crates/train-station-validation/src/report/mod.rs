//! Report entry points: JSONL records, codec, and schema validation.

pub(crate) mod bundle;
mod codec;
mod fields;
pub(crate) mod input;
mod outcomes;
mod parser;
mod records;
pub mod replay;
mod report_file;
mod roofline;
mod semantic;
mod semantic_sources;
mod semantic_timing;
mod stream;
#[cfg(test)]
mod tests;
mod validate;

pub use bundle::verify_bundle;
pub(crate) use codec::parse_json_with;
pub use codec::{
    JSON_INTEGER_MAX, JsonNumber, JsonObject, JsonValue, SCHEMA_VERSION, parse_json, write_json,
};
pub use report_file::ReportFile;
pub use stream::validate_jsonl_report;
pub use validate::validate_jsonl_record_schema;

use std::io::Write;

use crate::{ValidationError, ValidationErrorKind};

/// JSONL record discriminator.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RecordKind {
    RunManifest,
    CaseDefinition,
    ValidationResult,
    BenchmarkSample,
    RunSummary,
}

impl RecordKind {
    /// Returns the wire name of the record kind.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunManifest => "run_manifest",
            Self::CaseDefinition => "case_definition",
            Self::ValidationResult => "validation_result",
            Self::BenchmarkSample => "benchmark_sample",
            Self::RunSummary => "run_summary",
        }
    }

    /// Parses a wire name; an unknown name is a parse error.
    pub fn parse(name: &str) -> Result<Self, ValidationError> {
        match name {
            "run_manifest" => Ok(Self::RunManifest),
            "case_definition" => Ok(Self::CaseDefinition),
            "validation_result" => Ok(Self::ValidationResult),
            "benchmark_sample" => Ok(Self::BenchmarkSample),
            "run_summary" => Ok(Self::RunSummary),
            _ => Err(ValidationError::new(
                ValidationErrorKind::Parse,
                "unknown record kind",
            )),
        }
    }
}

/// Envelope identifiers for one JSONL record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordHeader {
    run_id: String,
    record_id: String,
    sequence: u64,
}

impl RecordHeader {
    /// Builds a header from the run id, record id and sequence number.
    pub fn new(run_id: impl Into<String>, record_id: impl Into<String>, sequence: u64) -> Self {
        Self {
            run_id: run_id.into(),
            record_id: record_id.into(),
            sequence,
        }
    }

    /// Returns the identifier of the run that owns the record.
    #[inline]
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Returns the identifier of this record within its run.
    #[inline]
    pub fn record_id(&self) -> &str {
        &self.record_id
    }

    /// Returns the position of the record within its run.
    #[inline]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// One schema envelope plus a payload object.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonRecord {
    schema_version: String,
    header: RecordHeader,
    kind: RecordKind,
    payload: JsonValue,
}

impl JsonRecord {
    /// Wraps a payload with its header and kind under the current schema version.
    pub fn new(header: RecordHeader, kind: RecordKind, payload: JsonValue) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_string(),
            header,
            kind,
            payload,
        }
    }

    /// Returns the schema version the record was written under.
    #[inline]
    pub fn schema_version(&self) -> &str {
        &self.schema_version
    }

    /// Returns the identifiers of the record.
    #[inline]
    pub const fn header(&self) -> &RecordHeader {
        &self.header
    }

    /// Returns the kind of the record.
    #[inline]
    pub const fn kind(&self) -> RecordKind {
        self.kind
    }

    /// Returns the payload of the record.
    #[inline]
    pub const fn payload(&self) -> &JsonValue {
        &self.payload
    }

    /// Converts the record to its JSON envelope; a payload or sequence outside the codec bounds is an error.
    pub fn to_value(&self) -> Result<JsonValue, ValidationError> {
        codec::check_json(&self.payload)?;
        let sequence = i64::try_from(self.header.sequence)
            .map_err(|_| ValidationError::codec("sequence exceeds integer range"))?;

        JsonValue::pairs(&[
            (
                "schema_version",
                JsonValue::String(self.schema_version.clone()),
            ),
            ("run_id", JsonValue::String(self.header.run_id.clone())),
            (
                "record_id",
                JsonValue::String(self.header.record_id.clone()),
            ),
            (
                "sequence",
                JsonValue::Number(JsonNumber::integer(sequence)?),
            ),
            ("kind", JsonValue::String(self.kind.as_str().to_string())),
            ("payload", self.payload.clone()),
        ])
    }
}

/// Writes one JSONL record and a trailing newline.
pub fn write_jsonl_record(
    writer: &mut impl Write,
    record: &JsonRecord,
) -> Result<(), ValidationError> {
    let value = record.to_value()?;
    validate::validate_record(&value)?;
    write_json(&value, writer)?;
    writer
        .write_all(b"\n")
        .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))
}
