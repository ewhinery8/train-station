//! Pinned proof evidence is copied and verified once, outside all clocks.

use std::path::Path;

use crate::ValidationError;
use crate::report::{JsonNumber, JsonValue};
use crate::worker::file_sha256;

pub(super) const BASE_INVENTORY: &[u8] = include_bytes!("pow-base-proof-inventory-v1.json");
pub(super) const FOLLOWUP_INVENTORY: &[u8] = include_bytes!("pow-followup-proof-inventory-v1.json");
const PROGRAM: &[u8] = include_bytes!("prove_followup.py");

/// Identity of one pinned proof file: name, byte length, SHA-256 and format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ProofFile {
    pub(super) name: &'static str,
    pub(super) byte_length: u64,
    pub(super) sha256: &'static str,
    pub(super) format: &'static str,
}

pub(super) const PROOFS: &[ProofFile] = &[
    ProofFile {
        name: "pow-base-proof-inventory-v1.json",
        byte_length: 176_407,
        sha256: "185efc3b1a85d8ddb09fdbb9130dec30850749689ecca38a2a7d7d1fd6e4975a",
        format: "json",
    },
    ProofFile {
        name: "pow-followup-proof-inventory-v1.json",
        byte_length: 78_233,
        sha256: "764f01e56f039f1c66ef42c930d1a3cb180710273498e985c3128d3be38fba8c",
        format: "json",
    },
    ProofFile {
        name: "prove_followup.py",
        byte_length: 10_803,
        sha256: "24a4d61544458937f8a2f5257859c25d144360488c5301095a92b144b5c3d08a",
        format: "py",
    },
];

/// Constructed only after all reviewed mathematical evidence identities match.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CertificateAuthority {
    _verified: (),
    pub(super) projection_verified: bool,
}

impl CertificateAuthority {
    #[cfg(test)]
    pub(super) const fn for_tests() -> Self {
        Self {
            _verified: (),
            projection_verified: true,
        }
    }

    pub(crate) fn capture(root: &Path) -> Result<Self, ValidationError> {
        let destination = root.join("certificates/proofs");
        std::fs::create_dir_all(&destination)
            .map_err(|error| ValidationError::setup(error.to_string()))?;

        for (proof, content) in PROOFS
            .iter()
            .zip([BASE_INVENTORY, FOLLOWUP_INVENTORY, PROGRAM])
        {
            std::fs::write(destination.join(proof.name), content)
                .map_err(|error| ValidationError::setup(error.to_string()))?;
        }

        super::projection::capture(root)?;
        Self::from_projection_run(root)
    }

    pub(crate) fn from_run(root: &Path) -> Result<Self, ValidationError> {
        let canonical = std::fs::canonicalize(root)
            .map_err(|error| ValidationError::setup(error.to_string()))?;

        for proof in PROOFS {
            let path = std::fs::canonicalize(root.join("certificates/proofs").join(proof.name))
                .map_err(|error| ValidationError::setup(error.to_string()))?;

            if !path.starts_with(&canonical) {
                return Err(ValidationError::setup(
                    "mathematical proof escapes run directory",
                ));
            }

            verify(&path, proof.byte_length, proof.sha256)?;
        }

        Ok(Self {
            _verified: (),
            projection_verified: false,
        })
    }

    pub(super) fn from_projection_run(root: &Path) -> Result<Self, ValidationError> {
        let mut authority = Self::from_run(root)?;
        super::projection::verify_proofs(root)?;
        authority.projection_verified = true;
        Ok(authority)
    }
}

pub(super) fn verify(path: &Path, length: u64, hash: &str) -> Result<(), ValidationError> {
    let metadata =
        std::fs::metadata(path).map_err(|error| ValidationError::setup(error.to_string()))?;

    if !metadata.is_file() || metadata.len() != length || file_sha256(path)? != hash {
        return Err(ValidationError::setup(format!(
            "mathematical certificate evidence identity mismatch: {}",
            path.display()
        )));
    }

    Ok(())
}

pub(super) fn proof_artifacts() -> Result<JsonValue, ValidationError> {
    proof_files(PROOFS)
}

pub(super) fn proof_files(proofs: &[ProofFile]) -> Result<JsonValue, ValidationError> {
    let mut files = Vec::with_capacity(proofs.len());

    for proof in proofs {
        let name = proof.name;
        files.push(JsonValue::pairs(&[
            ("artifact_id", JsonValue::String(format!("proof-{name}"))),
            (
                "path",
                JsonValue::String(format!("certificates/proofs/{name}")),
            ),
            ("format", JsonValue::String(proof.format.to_string())),
            (
                "byte_length",
                JsonValue::Number(JsonNumber::integer(proof.byte_length as i64)?),
            ),
            ("sha256", JsonValue::String(proof.sha256.to_string())),
        ])?);
    }

    Ok(JsonValue::Array(files))
}
