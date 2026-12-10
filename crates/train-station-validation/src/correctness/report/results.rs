//! Raw correctness rows plus separate hashed exception evidence.

use super::{ReportWriter, ResultWrite};
use crate::ValidationError;
use crate::correctness::report::helpers::accuracy_fields;
use crate::correctness::report_json::{comparison_json, unique_path_ids};
use crate::correctness::{CheckKind, CheckStatus};
use crate::report::{JsonValue, RecordKind};

impl ReportWriter {
    pub fn write_result(&mut self, result: ResultWrite<'_>) -> Result<(), ValidationError> {
        let evidence = self.result_evidence(&result)?;

        let ResultWrite {
            case_id,
            check_id,
            kind,
            status,
            reason,
            comparison,
            paths,
            policy,
            evidence: _,
            accuracy,
            certified: _,
        } = result;

        let reason_value = match (status, reason) {
            (CheckStatus::Pass, _) => JsonValue::Null,
            (_, Some(text)) => JsonValue::String(text.to_string()),
            (_, None) => JsonValue::String("check failed".to_string()),
        };

        let selected = JsonValue::Array(vec![JsonValue::pairs(&[
            ("engine_id", JsonValue::String("candidate".to_string())),
            ("path_ids", JsonValue::Array(unique_path_ids(paths))),
        ])?]);

        let (max_ulp, ulp_histogram, bound_ratio_max, invariance, disagrees) =
            accuracy_fields(accuracy)?;

        let payload = JsonValue::pairs(&[
            ("case_id", JsonValue::String(case_id.to_string())),
            ("check_id", JsonValue::String(check_id.to_string())),
            ("check_kind", JsonValue::String(kind.as_str().to_string())),
            (
                "targets",
                JsonValue::Array(vec![JsonValue::String("out-0".to_string())]),
            ),
            (
                "engine_ids",
                JsonValue::Array(vec![
                    JsonValue::String("candidate".to_string()),
                    JsonValue::String("libtorch".to_string()),
                ]),
            ),
            ("status", JsonValue::String(status.as_str().to_string())),
            ("reason", reason_value),
            ("comparison", comparison_json(comparison, policy)?),
            ("selected_paths", selected),
            ("evidence", evidence),
            (
                "replay",
                JsonValue::String(self.replay_command(case_id, check_id)),
            ),
            ("max_ulp", max_ulp),
            ("ulp_histogram", ulp_histogram),
            ("bound_ratio_max", bound_ratio_max),
            ("invariance", invariance),
            ("oracle_disagrees_with_libtorch", disagrees),
        ])?;

        let record_id = format!("result-{}", self.sequence);
        self.write((RecordKind::ValidationResult, record_id.as_str()), payload)
    }

    fn result_evidence(&mut self, result: &ResultWrite<'_>) -> Result<JsonValue, ValidationError> {
        let ResultWrite {
            case_id,
            check_id,
            kind,
            status,
            evidence,
            certified,
            ..
        } = *result;

        let relative = format!("results/{check_id}.bin");
        let raw = self
            .artifacts
            .write((check_id, &relative, "bin"), evidence)?;

        let mut evidence = vec![raw.clone()];
        if let Some(certificate) = certified {
            if kind != CheckKind::Vjp || status != CheckStatus::Fail {
                return Err(ValidationError::setup(
                    "native certificate requires an unchanged raw VJP Fail",
                ));
            }

            let inputs = self.reconciliation.case_inputs(case_id)?;
            let payload = certificate.json(raw, inputs)?;
            let mut bytes = Vec::new();
            crate::report::write_json(&payload, &mut bytes)?;

            evidence.push(self.artifacts.write(
                (
                    &format!("native-error-{check_id}"),
                    &format!("results/{check_id}.native-error.json"),
                    "json",
                ),
                &bytes,
            )?);
        }

        self.reconciliation
            .note(check_id, (kind, status, certified.is_some()));

        Ok(JsonValue::Array(evidence))
    }
}
