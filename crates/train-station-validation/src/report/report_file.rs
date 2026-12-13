//! Durable report-file publication.
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::{JsonRecord, RecordKind, write_jsonl_record};
use crate::ValidationError;
use crate::report::bundle::{io_error, load_records, verify_records};
use crate::report::fields::schema_error;

/// A run stays under an incomplete name until a checked terminal summary is durable.
pub struct ReportFile {
    file: File,
    root: PathBuf,
    incomplete: PathBuf,
    terminal: bool,
}

impl ReportFile {
    /// Creates the incomplete report and publication lock; a completed report is an error.
    pub fn create(root: &Path) -> Result<Self, ValidationError> {
        std::fs::create_dir_all(root).map_err(io_error)?;
        if root.join("report.jsonl").exists() {
            return Err(schema_error("completed run is immutable"));
        }

        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(root.join("publication.lock"))
            .map_err(io_error)?;

        let incomplete = root.join("report.incomplete.jsonl");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&incomplete)
            .map_err(io_error)?;

        Ok(Self {
            file,
            root: root.to_owned(),
            incomplete,
            terminal: false,
        })
    }

    /// Appends one record and flushes it; a record after the terminal summary is an error.
    pub fn append(&mut self, record: &JsonRecord) -> Result<(), ValidationError> {
        if self.terminal {
            return Err(schema_error("record follows terminal summary"));
        }
        write_jsonl_record(&mut self.file, record)?;
        self.file.flush().map_err(io_error)?;
        self.terminal = record.kind() == RecordKind::RunSummary;
        Ok(())
    }

    /// Verifies the written records and publishes the report; a run without a terminal summary is an error.
    pub fn finish(self) -> Result<(), ValidationError> {
        if !self.terminal {
            return Err(schema_error("missing terminal summary"));
        }

        self.file.sync_all().map_err(io_error)?;
        let records = load_records(&self.incomplete)?;
        verify_records(&self.root, &records)?;

        let complete = self.root.join("report.jsonl");
        // The exclusive lifetime lock and immutable destination protect publication.
        std::fs::rename(&self.incomplete, &complete).map_err(io_error)?;

        #[cfg(unix)]
        File::open(&self.root)
            .and_then(|file| file.sync_all())
            .map_err(io_error)?;

        Ok(())
    }
}
