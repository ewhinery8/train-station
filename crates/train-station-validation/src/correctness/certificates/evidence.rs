//! Existing-schema artifact evidence; raw dumps remain distinct and unchanged.

use std::path::{Component, Path};

use crate::correctness::certificates::proof::{
    CertificateCase, CertifiedNativeError, NativeErrorAcceptance,
};
use crate::correctness::certificates::{CertificateAuthority, authority};
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_grads};
use crate::report::{JsonNumber, JsonObject, JsonValue, parse_json};
use crate::worker::{EncodedTensor, GradSlot, ProtocolLimits, file_sha256};
use crate::{Fixture, ValidationError};

impl CertifiedNativeError {
    pub(crate) fn json(
        &self,
        raw: JsonValue,
        inputs: JsonValue,
    ) -> Result<JsonValue, ValidationError> {
        if let Some(projection) = self.projection {
            return projection.json(self, (raw, inputs));
        }

        let integer = |value: u32| JsonNumber::integer(i64::from(value)).map(JsonValue::Number);
        let mut lanes = Vec::with_capacity(self.lanes.len());

        for lane in &self.lanes {
            lanes.push(JsonValue::pairs(&[
                (
                    "gradient_slot",
                    JsonValue::Number(JsonNumber::integer(lane.proof.slot.index() as i64)?),
                ),
                (
                    "storage_index",
                    JsonValue::Number(JsonNumber::integer(lane.storage_index as i64)?),
                ),
                (
                    "logical_index",
                    JsonValue::Number(JsonNumber::integer(lane.logical_index as i64)?),
                ),
                ("base_bits", integer(lane.base)?),
                ("exponent_bits", integer(lane.exponent)?),
                ("seed_bits", integer(lane.seed)?),
                ("candidate_bits", integer(lane.candidate)?),
                ("reference_bits", integer(lane.reference)?),
                ("certified_rn_bits", integer(lane.proof.rounded)?),
                (
                    "proof_basis",
                    JsonValue::String(lane.proof.rule.basis().as_str().to_string()),
                ),
                (
                    "proof_rule",
                    JsonValue::String(lane.proof.rule.as_str().to_string()),
                ),
            ])?);
        }

        JsonValue::pairs(&[
            (
                "kind",
                JsonValue::String("certified-native-error-v1".to_string()),
            ),
            ("case_id", JsonValue::String(self.case_id.clone())),
            ("operation", JsonValue::String(self.family.clone())),
            ("semantic_version", JsonValue::String("1.0.0".to_string())),
            ("check_kind", JsonValue::String("vjp".to_string())),
            (
                "candidate_criterion",
                JsonValue::String("unchanged-2-ulp-and-exact-class".to_string()),
            ),
            ("raw_evidence", raw),
            ("input_artifacts", inputs),
            ("proof_artifacts", authority::proof_artifacts()?),
            ("lanes", JsonValue::Array(lanes)),
        ])
    }
}

/// Reconstruct and reverify the exception from original artifacts, not its claims.
pub(crate) fn verify_report_exception(
    directory: &Path,
    case: &JsonObject,
    check: &JsonObject,
) -> Result<Option<NativeErrorAcceptance>, ValidationError> {
    if text(check, "status")? != "fail" || text(check, "check_kind")? != "vjp" {
        return Ok(None);
    }

    let id = format!("native-error-{}", text(check, "check_id")?);
    let evidence = check
        .get("evidence")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| ValidationError::setup("missing check evidence"))?;

    let Some(certificate) = evidence.iter().find(|value| {
        value
            .as_object()
            .and_then(|value| value.get("artifact_id"))
            .and_then(JsonValue::as_str)
            == Some(id.as_str())
    }) else {
        return Ok(None);
    };

    if matches!(text(case, "operation")?, "bmm_f64" | "linear_f64") {
        return super::projection::verify_report_exception(directory, (case, check), certificate);
    }

    let authority = CertificateAuthority::from_run(directory)?;
    let fixture = Fixture::decode(&read_artifact(directory, field(case, "fixture")?)?)?;
    let attributes = read_artifact(directory, field(case, "attributes")?)?;
    let seed_bytes = read_artifact(directory, field(case, "seed_fixture")?)?;

    if !seed_bytes.len().is_multiple_of(4) {
        return Err(ValidationError::setup(
            "certificate seed byte width mismatch",
        ));
    }

    let seed = crate::correctness::f32_values(&seed_bytes);
    let contract = read_artifact(directory, field(case, "contract")?)?;
    if contract
        != format!(
            "{}@{}\n",
            text(case, "operation")?,
            text(case, "semantic_version")?
        )
        .as_bytes()
    {
        return Err(ValidationError::setup(
            "certificate operation differs from original contract declaration",
        ));
    }

    let raw = evidence
        .first()
        .ok_or_else(|| ValidationError::setup("certificate lacks original raw dump"))?;
    let (candidate, reference) = decode_grad_dump(&read_artifact(directory, raw)?, &fixture)?;
    let comparison = compare_grads(&candidate, &reference, ComparisonPolicy::F32_IEEE);

    if comparison.status() != CheckStatus::Fail
        || crate::correctness::report_json::comparison_json(
            Some(&comparison),
            ComparisonPolicy::F32_IEEE,
        )? != *field(check, "comparison")?
        || comparison.reason() != Some(text(check, "reason")?)
    {
        return Err(ValidationError::setup(
            "certificate does not match the raw native comparison",
        ));
    }

    let claimed = parse_json(&read_artifact(directory, certificate)?)?;
    let Some(verified) = authority.classify(
        CertificateCase {
            id: text(case, "case_id")?,
            family: text(case, "operation")?,
            version: text(case, "semantic_version")?,
            fixture: &fixture,
            attributes: &attributes,
            seed: &seed,
        },
        (&candidate, &reference),
    ) else {
        return Err(ValidationError::setup(
            "native exception is not mathematically certified for this exact tuple and slot",
        ));
    };

    let inputs = JsonValue::Array(
        ["fixture", "attributes", "seed_fixture", "contract"]
            .iter()
            .map(|name| field(case, name).cloned())
            .collect::<Result<Vec<_>, _>>()?,
    );

    // All input artifacts, including the declared contract, must remain bound.
    for artifact in inputs.as_array().expect("array constructed above") {
        read_artifact(directory, artifact)?;
    }

    if verified.json(raw.clone(), inputs)? != claimed {
        return Err(ValidationError::setup(
            "native certificate tuple/evidence binding mismatch",
        ));
    }

    Ok(Some(verified.acceptance()))
}

pub(crate) fn read_artifact(
    directory: &Path,
    value: &JsonValue,
) -> Result<Vec<u8>, ValidationError> {
    let object = value
        .as_object()
        .ok_or_else(|| ValidationError::setup("certificate artifact is not an object"))?;
    let relative = Path::new(text(object, "path")?);

    if relative.is_absolute()
        || relative
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(ValidationError::setup(
            "certificate artifact escapes run directory",
        ));
    }

    let root = std::fs::canonicalize(directory)
        .map_err(|error| ValidationError::setup(error.to_string()))?;
    let path = std::fs::canonicalize(root.join(relative))
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    if !path.starts_with(root) {
        return Err(ValidationError::setup(
            "certificate artifact escapes run directory",
        ));
    }

    let length = field(object, "byte_length")?
        .as_number()
        .and_then(|number| number.as_integer())
        .and_then(|number| u64::try_from(number).ok())
        .ok_or_else(|| ValidationError::setup("invalid certificate artifact length"))?;

    let metadata =
        std::fs::metadata(&path).map_err(|error| ValidationError::setup(error.to_string()))?;
    if !metadata.is_file()
        || metadata.len() != length
        || length > ProtocolLimits::DEFAULT.max_decoded_alloc() as u64
        || file_sha256(&path)? != text(object, "sha256")?
    {
        return Err(ValidationError::setup(
            "certificate artifact identity mismatch",
        ));
    }

    std::fs::read(path).map_err(|error| ValidationError::setup(error.to_string()))
}

pub(crate) fn decode_grad_dump(
    bytes: &[u8],
    fixture: &Fixture,
) -> Result<(Vec<GradSlot>, Vec<GradSlot>), ValidationError> {
    let mut bytes = bytes;
    let candidate = group(&mut bytes, b'C', fixture)?;
    let reference = group(&mut bytes, b'R', fixture)?;

    if !bytes.is_empty() {
        return Err(ValidationError::setup("trailing raw gradient evidence"));
    }

    Ok((candidate, reference))
}

fn group(
    bytes: &mut &[u8],
    expected: u8,
    fixture: &Fixture,
) -> Result<Vec<GradSlot>, ValidationError> {
    if take(bytes, 1)? != [expected] || u32_field(bytes)? as usize != fixture.tensors().len() {
        return Err(ValidationError::setup(
            "raw gradient evidence arity/tag mismatch",
        ));
    }

    let mut slots = Vec::with_capacity(fixture.tensors().len());
    for input in fixture.tensors() {
        let tag = take(bytes, 1)?[0];
        let length = u32_field(bytes)? as usize;
        let data = take(bytes, length)?;

        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == input.base_id())
            .expect("decoded fixture has valid bases");

        slots.push(match tag {
            0 if length == 0 => GradSlot::Unused,
            1 if length == base.bytes().len() => GradSlot::Defined(EncodedTensor::new(
                base.shape().iter().map(|dim| *dim as u64).collect(),
                data.to_vec(),
            )),
            _ => {
                return Err(ValidationError::setup(
                    "raw gradient evidence slot mismatch",
                ));
            }
        });
    }

    Ok(slots)
}

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Result<&'a [u8], ValidationError> {
    let (head, rest) = bytes
        .split_at_checked(count)
        .ok_or_else(|| ValidationError::setup("truncated raw gradient evidence"))?;
    *bytes = rest;
    Ok(head)
}

fn u32_field(bytes: &mut &[u8]) -> Result<u32, ValidationError> {
    Ok(u32::from_le_bytes(
        take(bytes, 4)?.try_into().expect("four bytes requested"),
    ))
}

pub(super) fn field<'a>(
    object: &'a JsonObject,
    name: &str,
) -> Result<&'a JsonValue, ValidationError> {
    object
        .get(name)
        .ok_or_else(|| ValidationError::setup(format!("missing certificate field {name}")))
}

pub(super) fn text<'a>(object: &'a JsonObject, name: &str) -> Result<&'a str, ValidationError> {
    field(object, name)?
        .as_str()
        .ok_or_else(|| ValidationError::setup(format!("certificate field {name} is not text")))
}
