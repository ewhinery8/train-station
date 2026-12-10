//! Timing ledgers count scheduled blocks, independently of correctness obligations.
use std::collections::{HashMap, HashSet};

use crate::ValidationError;
use crate::report::JsonValue;
use crate::report::bundle::{Artifacts, payload, read_bounded, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::semantic::integer;

pub(super) fn verify(records: &[JsonValue], artifacts: &Artifacts) -> Result<(), ValidationError> {
    let summary = payload(records.last().expect("summary"))?;
    let coverage = object_of(get(summary, "coverage")?)?;

    let bytes = read_bounded(&artifacts.path(get(coverage, "ledger")?)?, 16 * 1024 * 1024)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| schema_error("timing ledger UTF8"))?;

    let mut lines = text.lines();
    let expected = lines
        .next()
        .and_then(|line| line.strip_prefix("expected_blocks="))
        .and_then(|value| value.parse::<u64>().ok())
        .ok_or_else(|| schema_error("timing schedule count absent"))?;
    let observed = lines
        .next()
        .and_then(|line| line.strip_prefix("observed_blocks="))
        .and_then(|value| value.parse::<u64>().ok())
        .ok_or_else(|| schema_error("timing observed count absent"))?;

    let samples: HashMap<_, _> = records
        .iter()
        .filter(|record| {
            string(object_of(record).expect("schema"), "kind").ok() == Some("benchmark_sample")
        })
        .map(|record| Ok((string(object_of(record)?, "record_id")?, payload(record)?)))
        .collect::<Result<_, ValidationError>>()?;

    if observed != samples.len() as u64 || expected != integer(coverage, "required")? {
        return Err(schema_error("timing schedule/summary counts disagree"));
    }

    let mut ids = HashSet::new();
    let mut cells = HashSet::new();
    let mut tallies = [0u64; 6];

    for line in lines {
        let fields: Vec<_> = line.split('\t').collect();
        if fields.len() != 7 || !ids.insert(fields[0]) {
            return Err(schema_error("invalid/duplicate timing ledger row"));
        }

        let sample = samples
            .get(fields[0])
            .ok_or_else(|| schema_error("ledger references absent sample"))?;
        let scope = object_of(get(sample, "scope")?)?;

        if string(sample, "case_id")? != fields[1]
            || string(scope, "scope_id")? != fields[3]
            || integer(sample, "process_repeat")?.to_string() != fields[4]
            || integer(sample, "sample_index")?.to_string() != fields[5]
            || string(sample, "status")? != fields[6]
        {
            return Err(schema_error("timing ledger/sample identity mismatch"));
        }

        if !cells.insert((fields[1], fields[3], fields[4], fields[5])) {
            return Err(schema_error("duplicated timing sample cell"));
        }

        let index = match fields[6] {
            "pass" => 0,
            "fail" => 1,
            "unsupported" => 2,
            "skipped" => 3,
            "inconclusive" => 4,
            _ => 5,
        };

        tallies[index] += 1;
    }

    if ids.len() != samples.len() || expected != observed {
        return Err(schema_error("timing schedule not fully observed"));
    }

    for (key, value) in [
        "passed",
        "failed",
        "unsupported",
        "skipped",
        "inconclusive",
        "harness_errors",
    ]
    .iter()
    .zip(tallies)
    {
        if integer(coverage, key)? != value {
            return Err(schema_error("timing outcome tally mismatch"));
        }
    }

    Ok(())
}
