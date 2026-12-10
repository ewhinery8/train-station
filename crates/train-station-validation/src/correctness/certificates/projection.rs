//! The two frozen S17.45 reference-path conflicts; no other projection result is exempt.

use std::path::Path;

use train_station::io::Sha256;

use super::authority::{self, CertificateAuthority, ProofFile};
use super::evidence::{decode_grad_dump, field, read_artifact, text};
use super::proof::{CertifiedNativeError, NativeErrorAcceptance};
use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::compare_wide::compare_wide_grads;
use crate::correctness::{CheckKind, CheckStatus, value_policy};
use crate::report::{JsonObject, JsonValue, parse_json};

const PROOFS: &[ProofFile] = &[
    ProofFile {
        name: "projection-bmm-proof-v1.json",
        byte_length: 18_305,
        sha256: "10e0b0c6018223dabc13248e4d5101412292726f445e1666717548b3136dc7d3",
        format: "json",
    },
    ProofFile {
        name: "projection-linear-proof-v1.json",
        byte_length: 19_367,
        sha256: "16301472b20eff216f91f6754e1094c63fae5f904839b037ee3ac78f3c384d7c",
        format: "json",
    },
];
const CONTENT: [&[u8]; 2] = [
    include_bytes!("projection-bmm-proof-v1.json"),
    include_bytes!("projection-linear-proof-v1.json"),
];
const SEED_SHA256: &str = "abf4f1e0244fa8a61266931efecc6a75bb5a3e838d8d1f40900f1d97854aefe1";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum ProjectionKind {
    Bmm,
    Linear,
}

impl ProjectionKind {
    fn of(id: &str, family: &str) -> Option<Self> {
        match (id, family) {
            ("bmm_f64-large_team-1", "bmm_f64") => Some(Self::Bmm),
            ("linear_f64-large_team-1", "linear_f64") => Some(Self::Linear),
            _ => None,
        }
    }

    #[inline]
    const fn hashes(self) -> (&'static str, &'static str) {
        match self {
            Self::Bmm => (
                "654e4e387ea52b6bebe667cc94d77c22d6a7dc54b56eca61614699b0128db678",
                "3f6e0f84f2f178807fc1812bf369fc70946cd40b55260b68d453dc7cfb0a1ddc",
            ),
            Self::Linear => (
                "2285acfc4220037bd206a52743ee79bbbdc1797fe03f7c94febb4bda3fb55c57",
                "d53b902b777cbd103d3a3e9ad538d53bf5fd986293d1a0c3cd27fc4ee6363ee5",
            ),
        }
    }

    pub(super) fn json(
        self,
        certificate: &CertifiedNativeError,
        artifacts: (JsonValue, JsonValue),
    ) -> Result<JsonValue, ValidationError> {
        let (raw, inputs) = artifacts;
        let proof = match self {
            Self::Bmm => &PROOFS[0],
            Self::Linear => &PROOFS[1],
        };

        JsonValue::pairs(&[
            (
                "kind",
                JsonValue::String("certified-reference-path-conflict-v1".into()),
            ),
            (
                "decision",
                JsonValue::String("DIV-S17.45-f64-projection-vjp".into()),
            ),
            ("case_id", JsonValue::String(certificate.case_id.clone())),
            ("operation", JsonValue::String(certificate.family.clone())),
            ("semantic_version", JsonValue::String("1.0.0".into())),
            ("check_kind", JsonValue::String("vjp".into())),
            ("parity", JsonValue::String("not_claimed".into())),
            (
                "candidate_criterion",
                JsonValue::String("frozen-canonical-words-and-independent-gates".into()),
            ),
            ("raw_evidence", raw),
            ("input_artifacts", inputs),
            (
                "proof_artifacts",
                authority::proof_files(std::slice::from_ref(proof))?,
            ),
        ])
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ProjectionCase<'a> {
    id: &'a str,
    family: &'a str,
    version: &'a str,
    fixture: &'a [u8],
    attributes: &'a [u8],
    seed: &'a [u8],
}

impl CertificateAuthority {
    pub(crate) fn classify_projection_case(
        &self,
        case: &SeedCase,
        raw: &[u8],
    ) -> Option<CertifiedNativeError> {
        ProjectionKind::of(&case.case_id, &case.family)?;

        if case.derivative_order != 1
            || case.scenario != "large_team"
            || case.force_path.is_some()
            || case.contract.name() != case.family
            || ![
                CheckKind::Vjp,
                CheckKind::GradientState,
                CheckKind::GradientOracle,
                CheckKind::CanonicalInvariance,
            ]
            .iter()
            .all(|kind| case.checks.contains(kind))
        {
            return None;
        }

        let fixture = case.fixture.encode().ok()?;
        let seed: Vec<_> = case
            .seed_wide
            .as_ref()?
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        self.classify_projection(
            ProjectionCase {
                id: &case.case_id,
                family: &case.family,
                version: case.contract.semantic_version(),
                fixture: &fixture,
                attributes: &case.attributes,
                seed: &seed,
            },
            raw,
        )
    }

    fn classify_projection(
        &self,
        case: ProjectionCase<'_>,
        raw: &[u8],
    ) -> Option<CertifiedNativeError> {
        let kind = ProjectionKind::of(case.id, case.family)?;
        let (fixture, gradients) = kind.hashes();

        if !self.projection_verified
            || case.version != "1.0.0"
            || !case.attributes.is_empty()
            || digest(case.fixture) != fixture
            || digest(case.seed) != SEED_SHA256
            || digest(raw) != gradients
        {
            return None;
        }

        Some(CertifiedNativeError {
            case_id: case.id.into(),
            family: case.family.into(),
            lanes: Vec::new(),
            projection: Some(kind),
        })
    }
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub(super) fn capture(root: &Path) -> Result<(), ValidationError> {
    let destination = root.join("certificates/proofs");

    for (proof, content) in PROOFS.iter().zip(CONTENT) {
        std::fs::write(destination.join(proof.name), content)
            .map_err(|error| ValidationError::setup(error.to_string()))?;
    }

    Ok(())
}

pub(super) fn verify_proofs(root: &Path) -> Result<(), ValidationError> {
    let canonical =
        std::fs::canonicalize(root).map_err(|error| ValidationError::setup(error.to_string()))?;

    for proof in PROOFS {
        let path = std::fs::canonicalize(root.join("certificates/proofs").join(proof.name))
            .map_err(|error| ValidationError::setup(error.to_string()))?;

        if !path.starts_with(&canonical) {
            return Err(ValidationError::setup(
                "projection proof escapes run directory",
            ));
        }

        authority::verify(&path, proof.byte_length, proof.sha256)?;
    }

    Ok(())
}

pub(super) fn verify_report_exception(
    root: &Path,
    records: (&JsonObject, &JsonObject),
    certificate: &JsonValue,
) -> Result<Option<NativeErrorAcceptance>, ValidationError> {
    let (case, check) = records;
    let authority = CertificateAuthority::from_projection_run(root)?;
    let fixture = read_artifact(root, field(case, "fixture")?)?;
    let attributes = read_artifact(root, field(case, "attributes")?)?;
    let seed = read_artifact(root, field(case, "seed_fixture")?)?;
    let contract = read_artifact(root, field(case, "contract")?)?;
    let family = text(case, "operation")?;
    let version = text(case, "semantic_version")?;
    let required = field(case, "required_checks")?
        .as_array()
        .ok_or_else(|| ValidationError::setup("missing projection obligations"))?;

    if contract != format!("{family}@{version}\n").as_bytes()
        || text(case, "scenario")? != "large_team"
        || field(case, "derivative_order")?
            .as_number()
            .and_then(|value| value.as_integer())
            != Some(1)
        || ![
            "vjp",
            "gradient_state",
            "gradient_oracle",
            "canonical_invariance",
        ]
        .iter()
        .all(|kind| required.iter().any(|value| value.as_str() == Some(kind)))
    {
        return Err(ValidationError::setup(
            "projection certificate contract mismatch",
        ));
    }

    let evidence = field(check, "evidence")?
        .as_array()
        .ok_or_else(|| ValidationError::setup("missing raw projection dump"))?;
    let raw = evidence
        .first()
        .ok_or_else(|| ValidationError::setup("missing raw projection dump"))?;
    let raw_bytes = read_artifact(root, raw)?;

    let verified = authority
        .classify_projection(
            ProjectionCase {
                id: text(case, "case_id")?,
                family,
                version,
                fixture: &fixture,
                attributes: &attributes,
                seed: &seed,
            },
            &raw_bytes,
        )
        .ok_or_else(|| {
            ValidationError::setup("projection conflict is not the frozen reviewed observation")
        })?;

    let decoded = crate::Fixture::decode(&fixture)?;
    let (candidate, reference) = decode_grad_dump(&raw_bytes, &decoded)?;
    let comparison = compare_wide_grads(&candidate, &reference, |slot| {
        crate::correctness::execute::wide_gradient_policy(family, &decoded, slot)
    });

    if comparison.status() != CheckStatus::Fail
        || crate::correctness::report_json::comparison_json(
            Some(&comparison),
            value_policy(family),
        )? != *field(check, "comparison")?
        || comparison.reason() != Some(text(check, "reason")?)
    {
        return Err(ValidationError::setup(
            "projection certificate raw comparison mismatch",
        ));
    }

    let inputs = JsonValue::Array(
        ["fixture", "attributes", "seed_fixture", "contract"]
            .iter()
            .map(|name| field(case, name).cloned())
            .collect::<Result<_, _>>()?,
    );
    let claimed = parse_json(&read_artifact(root, certificate)?)?;
    if verified.json(raw.clone(), inputs)? != claimed {
        return Err(ValidationError::setup(
            "projection certificate input/evidence binding mismatch",
        ));
    }

    Ok(Some(verified.acceptance()))
}

#[cfg(all(test, feature = "libtorch-reference"))]
mod tests;
