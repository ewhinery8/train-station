//! Explicit reconciliation; never silently rewrite raw Fail rows or the frozen ledger.

use std::collections::BTreeMap;

use crate::ValidationError;
use crate::correctness::artifacts::ArtifactBinder;
use crate::correctness::{CheckKind, CheckStatus, CoverageCounts};
use crate::report::{JsonNumber, JsonValue, write_json};

#[derive(Default, Debug)]
pub(super) struct RunReconciliation {
    cases: BTreeMap<String, JsonValue>,
    raw_failed: u64,
    certified: Vec<String>,
    blocking: u64,
}

impl RunReconciliation {
    pub(super) fn bind_case(&mut self, id: &str, inputs: JsonValue) -> Result<(), ValidationError> {
        if let Some(existing) = self.cases.get(id) {
            if *existing != inputs {
                return Err(ValidationError::setup(
                    "case identity reused with different certificate inputs",
                ));
            }
        } else {
            self.cases.insert(id.to_string(), inputs);
        }

        Ok(())
    }

    pub(super) fn case_inputs(&self, id: &str) -> Result<JsonValue, ValidationError> {
        self.cases
            .get(id)
            .cloned()
            .ok_or_else(|| ValidationError::setup("native certificate lacks original case inputs"))
    }

    pub(super) fn note(&mut self, id: &str, verdict: (CheckKind, CheckStatus, bool)) {
        let (kind, status, certified) = verdict;
        if status == CheckStatus::Fail {
            self.raw_failed += 1;
            if kind == CheckKind::Vjp && certified {
                self.certified.push(id.to_string());
            } else {
                self.blocking += 1;
            }
        }
    }

    pub(super) fn write(
        &self,
        artifacts: &ArtifactBinder,
        coverage: CoverageCounts,
    ) -> Result<JsonValue, ValidationError> {
        let count = |number: u64| JsonNumber::integer(number as i64).map(JsonValue::Number);
        let object = JsonValue::pairs(&[
            (
                "kind",
                JsonValue::String("raw-failure-reconciliation-v1".to_string()),
            ),
            (
                "ledger",
                artifacts.existing(("ledger", "ledger.txt", "txt"))?,
            ),
            ("raw_failed_checks", count(self.raw_failed)?),
            (
                "certified_native_error_checks",
                count(self.certified.len() as u64)?,
            ),
            ("blocking_failed_checks", count(self.blocking)?),
            (
                "accepted_native_error_obligations",
                count(coverage.certified_native_errors())?,
            ),
            (
                "certified_check_ids",
                JsonValue::Array(
                    self.certified
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("raw_status_preserved", JsonValue::Bool(true)),
            ("parity", JsonValue::String("not_claimed".to_string())),
            (
                "acceptance",
                JsonValue::String(
                    "raw Pass or verified typed native error; every other raw Fail blocks"
                        .to_string(),
                ),
            ),
        ])?;

        let mut bytes = Vec::new();
        write_json(&object, &mut bytes)?;

        artifacts.write(
            (
                "ledger-reconciliation",
                "ledger-reconciliation.json",
                "json",
            ),
            &bytes,
        )
    }
}

#[cfg(test)]
mod tests;
