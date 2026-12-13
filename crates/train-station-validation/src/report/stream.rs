//! Single-pass report integrity; completed payloads are not retained.
use std::collections::{HashMap, HashSet};

use super::RecordKind;
use crate::report::JsonObject;
use crate::report::codec::{JsonValue, parse_json_with};
use crate::report::fields::{count, get, identifier, object_of, schema_error};
use crate::report::validate::validate_record;
use crate::{ValidationError, worker::ProtocolLimits};

/// Unique ids, ordered envelopes, manifest/case references, and one terminal summary.
pub fn validate_jsonl_report(bytes: &[u8]) -> Result<(), ValidationError> {
    validate_jsonl_report_with(bytes, ProtocolLimits::DEFAULT)
}

/// Limits bound each record and the retained report identity index separately.
pub fn validate_jsonl_report_with(
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    let mut state = ReportState::default();
    let mut budget = limits.max_decoded_alloc();

    for line in bytes.split(|byte| *byte == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let value = parse_json_with(line, limits)?;
        validate_record(&value)?;
        state.accept(&value, &mut budget)?;
    }

    state.finish()
}

#[derive(Default)]
pub(super) struct ReportState {
    run: Option<String>,
    last_sequence: Option<i64>,
    finished: bool,
    records: HashSet<String>,
    cases: HashSet<String>,
    checks: HashSet<String>,
    required_by_case: HashMap<String, Vec<String>>,
    kinds_by_case: HashMap<String, HashSet<String>>,
    engines: HashSet<String>,
    profiles: HashSet<String>,
}

/// The decoded fields every record carries.
#[derive(Clone, Copy)]
struct Envelope<'a> {
    kind: RecordKind,
    run: &'a str,
    payload: &'a JsonObject,
}

impl ReportState {
    pub(super) fn finish(self) -> Result<(), ValidationError> {
        if !self.finished {
            return Err(schema_error("report must end with run_summary"));
        }
        Ok(())
    }

    pub(super) fn accept(
        &mut self,
        value: &JsonValue,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        if self.finished {
            return Err(schema_error("records after terminal summary"));
        }

        let object = object_of(value)?;
        let kind = RecordKind::parse(identifier(get(object, "kind")?)?)?;
        let payload = object_of(get(object, "payload")?)?;
        let run = identifier(get(object, "run_id")?)?;
        let sequence = count(get(object, "sequence")?)?;

        self.require_increasing(sequence)?;
        let envelope = Envelope { kind, run, payload };
        self.bind_run(&envelope, budget)?;

        let record = identifier(get(object, "record_id")?)?;
        if !remember(&mut self.records, record, budget)? {
            return Err(schema_error("duplicate record_id"));
        }

        self.last_sequence = Some(sequence);
        self.record_case_reference(&envelope, budget)?;
        self.record_check_kind(&envelope, budget)?;
        self.verify_references(payload)?;

        if kind == RecordKind::RunSummary {
            self.verify_summary(payload)?;
        }
        self.finished = kind == RecordKind::RunSummary;
        Ok(())
    }

    fn require_increasing(&self, sequence: i64) -> Result<(), ValidationError> {
        if self
            .last_sequence
            .is_some_and(|previous| sequence <= previous)
        {
            return Err(schema_error("sequence is not increasing"));
        }
        Ok(())
    }

    /// The first record must be the manifest; later records must carry its run id.
    fn bind_run(
        &mut self,
        envelope: &Envelope<'_>,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        let Envelope { kind, run, payload } = *envelope;

        if let Some(expected) = &self.run {
            if expected != run {
                return Err(schema_error("run_id mismatch"));
            }
            if kind == RecordKind::RunManifest {
                return Err(schema_error("duplicate run_manifest"));
            }

            return Ok(());
        }

        if kind != RecordKind::RunManifest {
            return Err(schema_error("report must begin with run_manifest"));
        }

        charge(run, budget)?;
        self.run = Some(run.to_owned());
        self.remember_manifest_identities(payload, budget)
    }

    fn remember_manifest_identities(
        &mut self,
        payload: &JsonObject,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        for (name, key, target) in [
            ("engines", "engine_id", &mut self.engines),
            ("profiles", "profile_id", &mut self.profiles),
        ] {
            for item in get(payload, name)?.as_array().expect("validated array") {
                let id = identifier(get(object_of(item)?, key)?)?;
                if !remember(target, id, budget)? {
                    return Err(schema_error("duplicate manifest identity"));
                }
            }
        }
        Ok(())
    }

    /// A case definition registers its obligations; a result or sample must name a defined case.
    fn record_case_reference(
        &mut self,
        envelope: &Envelope<'_>,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        let Envelope { kind, payload, .. } = *envelope;

        if kind == RecordKind::CaseDefinition {
            return self.record_case_definition(payload, budget);
        }

        if matches!(
            kind,
            RecordKind::ValidationResult | RecordKind::BenchmarkSample
        ) && !self.cases.contains(identifier(get(payload, "case_id")?)?)
        {
            return Err(schema_error(
                "case reference precedes definition or is unknown",
            ));
        }

        Ok(())
    }

    fn record_case_definition(
        &mut self,
        payload: &JsonObject,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        let case = identifier(get(payload, "case_id")?)?;

        if !remember(&mut self.cases, case, budget)? {
            return Err(schema_error("duplicate case_id"));
        }

        // Distinct fixtures may witness one obligation. The record schema still
        // requires unique obligation ids within each case definition.
        let required = get(payload, "required_checks")?
            .as_array()
            .expect("validated checks");

        charge(case, budget)?;
        *budget = budget
            .checked_sub(required.len() * std::mem::size_of::<String>())
            .ok_or_else(|| schema_error("report identity index exceeds limit"))?;

        let required = required
            .iter()
            .map(|item| {
                let id = identifier(item)?;
                charge(id, budget)?;
                Ok(id.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        self.required_by_case.insert(case.to_string(), required);
        Ok(())
    }

    /// Notes which kinds of evidence each case has produced, for the completion check.
    fn record_check_kind(
        &mut self,
        envelope: &Envelope<'_>,
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        let Envelope { kind, payload, .. } = *envelope;
        if kind == RecordKind::ValidationResult {
            let check = identifier(get(payload, "check_id")?)?;
            if !remember(&mut self.checks, check, budget)? {
                return Err(schema_error("duplicate check_id"));
            }

            let case = identifier(get(payload, "case_id")?)?;
            let kind_name = identifier(get(payload, "check_kind")?)?;
            self.remember_kind((case, kind_name), budget)?;
        } else if kind == RecordKind::BenchmarkSample {
            let case = identifier(get(payload, "case_id")?)?;
            self.remember_kind(
                (
                    case,
                    if identifier(get(payload, "experiment")?)? == "memory" {
                        "memory"
                    } else {
                        "timing"
                    },
                ),
                budget,
            )?;
        }
        Ok(())
    }

    fn remember_kind(
        &mut self,
        identity: (&str, &str),
        budget: &mut usize,
    ) -> Result<(), ValidationError> {
        let (case, kind) = identity;

        if !self.kinds_by_case.contains_key(case) {
            charge(case, budget)?;
            self.kinds_by_case.insert(case.to_string(), HashSet::new());
        }

        remember(
            self.kinds_by_case.get_mut(case).expect("inserted case"),
            kind,
            budget,
        )?;
        Ok(())
    }

    /// Profile and engine ids named by a record must come from the manifest.
    fn verify_references(&self, payload: &JsonObject) -> Result<(), ValidationError> {
        if let Some(profile) = payload.get("profile_id")
            && !self.profiles.contains(identifier(profile)?)
        {
            return Err(schema_error("unknown profile_id"));
        }

        if let Some(engine) = payload.get("engine_id") {
            self.engine(engine)?;
        }

        if let Some(engines) = payload.get("engine_ids") {
            for engine in engines.as_array().expect("validated engines") {
                self.engine(engine)?;
            }
        }

        if let Some(mappings) = payload.get("mappings") {
            for mapping in mappings.as_array().expect("validated mappings") {
                self.engine(get(object_of(mapping)?, "engine_id")?)?;
            }
        }

        Ok(())
    }

    fn verify_summary(&self, payload: &JsonObject) -> Result<(), ValidationError> {
        let coverage = object_of(get(payload, "coverage")?)?;
        let required = count(get(coverage, "required")?)?;
        let tallied = count(get(coverage, "passed")?)?
            + count(get(coverage, "failed")?)?
            + count(get(coverage, "unsupported")?)?
            + count(get(coverage, "skipped")?)?
            + count(get(coverage, "inconclusive")?)?
            + count(get(coverage, "harness_errors")?)?
            + count(get(coverage, "pending")?)?;

        if tallied != required {
            return Err(schema_error("coverage counters do not reconcile"));
        }

        let completion = identifier(get(payload, "completion")?)?;
        if completion == "complete" {
            self.require_complete_checks()?;
        }
        Ok(())
    }

    fn require_complete_checks(&self) -> Result<(), ValidationError> {
        for (case, required_checks) in &self.required_by_case {
            let observed = self.kinds_by_case.get(case);
            for check in required_checks {
                if !observed.is_some_and(|set| set.contains(check)) {
                    return Err(schema_error("complete report missing a required check"));
                }
            }
        }
        Ok(())
    }

    fn engine(&self, value: &JsonValue) -> Result<(), ValidationError> {
        if !self.engines.contains(identifier(value)?) {
            return Err(schema_error("unknown engine_id"));
        }
        Ok(())
    }
}

fn remember(
    index: &mut HashSet<String>,
    value: &str,
    budget: &mut usize,
) -> Result<bool, ValidationError> {
    if index.contains(value) {
        return Ok(false);
    }

    charge(value, budget)?;
    index.insert(value.to_owned());

    Ok(true)
}

fn charge(value: &str, budget: &mut usize) -> Result<(), ValidationError> {
    // Conservative hash-table growth/header allowance in addition to string bytes.
    *budget = budget
        .checked_sub(value.len() + 128)
        .ok_or_else(|| schema_error("report identity index exceeds limit"))?;
    Ok(())
}
