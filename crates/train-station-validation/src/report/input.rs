//! File budgets are independent of per-record protocol and retained-index budgets.
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use crate::ValidationError;
use crate::report::JsonValue;
use crate::report::bundle::io_error;
use crate::report::codec::parse_accounted;
use crate::report::fields::schema_error;
use crate::report::stream::ReportState;
use crate::report::validate::validate_record;
use crate::worker::ProtocolLimits;

pub(crate) const MAX_REPORT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_RECORDS: usize = 2_000_000;
const MAX_INDEX_BYTES: usize = 1024 * 1024 * 1024;
// The existing semantic and replay owners retain JSON. Keep this ceiling explicit;
// 32-bit hosts can inspect smaller reports but cannot retain a full native seed.
const MAX_DECODED_BYTES: usize = if usize::BITS >= 64 {
    (12_u64 * 1024 * 1024 * 1024) as usize
} else {
    1024 * 1024 * 1024
};

#[derive(Debug)]
pub(crate) struct ReportReader {
    reader: BufReader<File>,
    line: Vec<u8>,
    remaining: u64,
    records: usize,
}

impl ReportReader {
    pub(crate) fn open(path: &Path) -> Result<Self, ValidationError> {
        let file = File::open(path).map_err(io_error)?;
        let metadata = file.metadata().map_err(io_error)?;

        if !metadata.is_file() || metadata.len() > MAX_REPORT_BYTES {
            return Err(schema_error("report exceeds input byte budget"));
        }

        Ok(Self {
            reader: BufReader::new(file),
            line: Vec::new(),
            remaining: MAX_REPORT_BYTES,
            records: 0,
        })
    }

    pub(crate) fn next(&mut self) -> Result<Option<(JsonValue, usize)>, ValidationError> {
        loop {
            self.line.clear();
            let frame = ProtocolLimits::DEFAULT.max_frame() as u64;

            let read = self
                .reader
                .by_ref()
                .take((frame + 1).min(self.remaining + 1))
                .read_until(b'\n', &mut self.line)
                .map_err(io_error)?;

            self.remaining = self
                .remaining
                .checked_sub(read as u64)
                .ok_or_else(|| schema_error("report exceeds input byte budget"))?;

            if read == 0 {
                return Ok(None);
            }

            if self.line.last() == Some(&b'\n') {
                self.line.pop();
            }

            if self.line.len() as u64 > frame {
                return Err(schema_error("JSON record exceeds input limit"));
            }

            if self.line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            self.records += 1;
            if self.records > MAX_RECORDS {
                return Err(schema_error("report record count exceeds limit"));
            }

            return parse_accounted(&self.line, ProtocolLimits::DEFAULT).map(Some);
        }
    }
}

pub(crate) fn load_records(path: &Path) -> Result<Vec<JsonValue>, ValidationError> {
    load_with_budget(path, MAX_DECODED_BYTES)
}

fn load_with_budget(
    path: &Path,
    mut decoded_budget: usize,
) -> Result<Vec<JsonValue>, ValidationError> {
    let mut reader = ReportReader::open(path)?;
    let mut state = ReportState::default();
    let mut index_budget = MAX_INDEX_BYTES;
    let mut records = Vec::new();

    while let Some((record, allocated)) = reader.next()? {
        // Include the outer Vec slot and allocation/header allowance per record.
        decoded_budget = decoded_budget
            .checked_sub(allocated + 2 * std::mem::size_of::<JsonValue>() + 128)
            .ok_or_else(|| schema_error("report decoded storage exceeds limit"))?;

        validate_record(&record)?;
        state.accept(&record, &mut index_budget)?;
        records.push(record);
    }
    state.finish()?;
    Ok(records)
}

pub(crate) fn validate_file(path: &Path) -> Result<(), ValidationError> {
    let mut reader = ReportReader::open(path)?;
    let mut state = ReportState::default();
    let mut budget = MAX_INDEX_BYTES;

    while let Some((record, _)) = reader.next()? {
        validate_record(&record)?;
        state.accept(&record, &mut budget)?;
    }

    state.finish()
}

#[cfg(test)]
pub(crate) fn pad_test_report(path: &Path) {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    let mut padding = vec![b' '; 1024 * 1024];
    padding.push(b'\n');

    for _ in 0..129 {
        file.write_all(&padding).unwrap();
    }
}

#[cfg(test)]
mod tests;
