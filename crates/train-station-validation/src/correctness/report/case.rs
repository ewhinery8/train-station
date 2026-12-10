//! Artifact writes and the case-definition payload for one seed case.

use super::{ReportWriter, typed_cast_gradient};
use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::f32_bytes;
use crate::correctness::report_json::{mapping, tensor_json_values};
use crate::report::{JsonNumber, JsonValue};

/// The hashed artifact references one case definition carries.
pub(super) struct CaseArtifacts {
    fixture: JsonValue,
    attributes: JsonValue,
    seed: JsonValue,
    contract: JsonValue,
    recipe: JsonValue,
}

impl CaseArtifacts {
    /// The four references the reconciliation binds to the case, in report order.
    pub(super) fn bound_references(&self) -> JsonValue {
        JsonValue::Array(vec![
            self.fixture.clone(),
            self.attributes.clone(),
            self.seed.clone(),
            self.contract.clone(),
        ])
    }
}

impl ReportWriter {
    pub(super) fn write_case_artifacts(
        &mut self,
        case: &SeedCase,
    ) -> Result<CaseArtifacts, ValidationError> {
        let prefix = format!("cases/{}", case.case_id);

        let fixture = self.artifacts.write(
            ("fixture", &format!("{prefix}/fixture.bin"), "bin"),
            &case.fixture.encode()?,
        )?;

        let attributes = self.artifacts.write(
            ("attributes", &format!("{prefix}/attributes.bin"), "bin"),
            &case.attributes,
        )?;

        let seed = if let Some(seed) = &case.seed {
            self.artifacts.write(
                ("seed", &format!("{prefix}/seed.bin"), "bin"),
                &f32_bytes(seed),
            )?
        } else if let Some(seed) = &case.seed_wide {
            // The cotangent is stored in the output dtype: F32 for a narrowing cast, else F64.
            let bytes: Vec<u8> = if case.family == "cast_f64_to_f32" {
                seed.iter()
                    .flat_map(|value| (*value as f32).to_le_bytes())
                    .collect()
            } else {
                seed.iter().flat_map(|value| value.to_le_bytes()).collect()
            };
            self.artifacts
                .write(("seed", &format!("{prefix}/seed.bin"), "bin"), &bytes)?
        } else if case.derivative_order == 1
            && crate::correctness::scalar_rhs::FAMILIES.contains(&case.family.as_str())
        {
            let scenario = crate::correctness::scalar_rhs::scenarios(&case.family)
                .into_iter()
                .find(|scenario| scenario.name() == case.scenario)
                .ok_or_else(|| ValidationError::setup("unknown scalar seed scenario"))?;
            self.artifacts.write(
                ("seed", &format!("{prefix}/seed.bin"), "bin"),
                scenario.seed().bytes(),
            )?
        } else if let Some(seed) = crate::correctness::ternary_typed::seed_for(case) {
            self.artifacts
                .write(("seed", &format!("{prefix}/seed.bin"), "bin"), seed.bytes())?
        } else if let Some(seed) = crate::correctness::parity_rows::seed_for(case) {
            self.artifacts
                .write(("seed", &format!("{prefix}/seed.bin"), "bin"), seed.bytes())?
        } else if let Some(seed) = super::seed::scenario_seed(case) {
            self.artifacts
                .write(("seed", &format!("{prefix}/seed.bin"), "bin"), seed.bytes())?
        } else if let Some(scenario) = typed_cast_gradient(case) {
            // The cotangent is stored in the result's own element type, as the wire carries it.
            self.artifacts.write(
                ("seed", &format!("{prefix}/seed.bin"), "bin"),
                scenario.seed_encoded().bytes(),
            )?
        } else {
            JsonValue::Null
        };

        let contract = self.artifacts.write(
            ("contract", &format!("{prefix}/contract.txt"), "txt"),
            format!(
                "{}@{}\n",
                case.contract.name(),
                case.contract.semantic_version()
            )
            .as_bytes(),
        )?;

        let recipe = self.artifacts.write(
            ("recipe", &format!("{prefix}/recipe.txt"), "txt"),
            case.contract
                .reference_recipe()
                .unwrap_or("unmapped")
                .as_bytes(),
        )?;

        Ok(CaseArtifacts {
            fixture,
            attributes,
            seed,
            contract,
            recipe,
        })
    }

    pub(super) fn case_payload(
        &self,
        case: &SeedCase,
        artifacts: CaseArtifacts,
    ) -> Result<JsonValue, ValidationError> {
        let CaseArtifacts {
            fixture,
            attributes,
            seed,
            contract,
            recipe,
        } = artifacts;

        let required: Vec<JsonValue> = case
            .checks
            .iter()
            .map(|kind| JsonValue::String(kind.as_str().to_string()))
            .collect();

        let grads = if case.derivative_order >= 1 {
            JsonValue::Array(
                case.fixture
                    .tensors()
                    .iter()
                    .map(|tensor| JsonValue::String(tensor.name().to_string()))
                    .collect(),
            )
        } else {
            JsonValue::Array(vec![])
        };

        JsonValue::pairs(&[
            ("case_id", JsonValue::String(case.case_id.clone())),
            (
                "operation",
                JsonValue::String(case.contract.name().to_string()),
            ),
            (
                "semantic_version",
                JsonValue::String(case.contract.semantic_version().to_string()),
            ),
            (
                "profile_id",
                JsonValue::String(self.provenance.profile_id.clone()),
            ),
            ("contract", contract),
            ("fixture", fixture),
            ("attributes", attributes),
            ("inputs", JsonValue::Array(tensor_json_values(case)?)),
            ("output_count", JsonValue::Number(JsonNumber::integer(1)?)),
            ("gradient_inputs", grads),
            ("seed_fixture", seed),
            (
                "derivative_order",
                JsonValue::Number(JsonNumber::integer(case.derivative_order as i64)?),
            ),
            ("scenario", JsonValue::String(case.scenario.clone())),
            (
                "obligation_ids",
                JsonValue::Array(
                    case.obligation_ids
                        .iter()
                        .map(|id| JsonValue::String(id.clone()))
                        .collect(),
                ),
            ),
            ("required_checks", JsonValue::Array(required)),
            (
                "mappings",
                JsonValue::Array(vec![mapping(case.equivalence, recipe)?]),
            ),
            (
                "replay",
                JsonValue::String(self.replay_command(
                    &case.case_id,
                    &format!(
                        "{}-{}-{}",
                        case.case_id,
                        case.force_path
                            .as_ref()
                            .map(|(name, _)| name.as_str())
                            .unwrap_or(case.path.as_str()),
                        case.checks
                            .first()
                            .expect("nonempty required checks")
                            .as_str()
                    ),
                )),
            ),
        ])
    }
}
