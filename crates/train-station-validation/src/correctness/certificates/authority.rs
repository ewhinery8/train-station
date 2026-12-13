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
        byte_length: 176_412,
        sha256: "a7731a30ec9a21bfb24c97ca6425fa728b9945faeaae25bdb0895d9413fdd7e4",
        format: "json",
    },
    ProofFile {
        name: "pow-followup-proof-inventory-v1.json",
        byte_length: 78_185,
        sha256: "5b0826e2a45097bfc642cdc6c89a9d0d8a363fbe1105d042e51a400c9081a5ba",
        format: "json",
    },
    ProofFile {
        name: "prove_followup.py",
        byte_length: 10_755,
        sha256: "58c4402fe029f88d8725a15e834aea9891b0576a98b1b716a63b47895f32222e",
        format: "py",
    },
];

/// Constructed only after all pinned mathematical evidence identities match.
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
