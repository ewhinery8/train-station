//! Hash-bound recipe metadata. Admission never imports tensors or invokes a numerical recipe.

mod codec;
mod graph;
mod shapes;
#[cfg(test)]
mod tests;
mod validate;

use train_station::io::Sha256;

use crate::worker::{CaseRequest, ProtocolLimits};
use crate::{Fixture, ValidationError};

pub(crate) const LIMITS: ProtocolLimits = ProtocolLimits::scaled(512 * 1024 * 1024);
const MAGIC: &[u8; 8] = b"TSAD0001";

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TensorMetadata {
    pub(crate) dtype: String,
    pub(crate) device: String,
    pub(crate) base_id: String,
    pub(crate) base_shape: Vec<usize>,
    pub(crate) byte_count: usize,
    pub(crate) content_sha256: [u8; 32],
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<isize>,
    pub(crate) offset: usize,
    pub(crate) leaf_id: Option<String>,
    pub(crate) recipe: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct FixtureMetadata {
    pub(crate) tensors: Vec<TensorMetadata>,
    pub(crate) ordinals: Vec<u32>,
}

impl FixtureMetadata {
    fn from_fixture(fixture: &Fixture) -> Result<Self, ValidationError> {
        let tensors = fixture
            .tensors()
            .iter()
            .map(|tensor| {
                let base = fixture
                    .bases()
                    .iter()
                    .find(|base| base.id() == tensor.base_id())
                    .ok_or_else(|| invalid("admission input references missing storage"))?;
                Ok(TensorMetadata {
                    dtype: base.dtype().into(),
                    device: base.device().into(),
                    base_id: base.id().into(),
                    base_shape: base.shape().to_vec(),
                    byte_count: base.bytes().len(),
                    content_sha256: Sha256::digest(base.bytes()),
                    shape: tensor.shape().to_vec(),
                    strides: tensor.byte_strides().to_vec(),
                    offset: tensor.byte_offset(),
                    leaf_id: tensor.leaf_id().map(str::to_string),
                    recipe: tensor.view_recipe().identifier()?,
                })
            })
            .collect::<Result<Vec<_>, ValidationError>>()?;

        Ok(Self {
            tensors,
            ordinals: fixture.output_ordinals().to_vec(),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StageMetadata {
    pub(crate) attributes: Vec<u8>,
    pub(crate) inputs: FixtureMetadata,
    pub(crate) seed: Option<FixtureMetadata>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SeedMetadata {
    pub(crate) shape: Vec<usize>,
    pub(crate) byte_count: usize,
    pub(crate) content_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Admission {
    pub(crate) request: CaseRequest,
    pub(crate) request_sha256: [u8; 32],
    pub(crate) fixture_sha256: [u8; 32],
    pub(crate) outer_seed: Option<SeedMetadata>,
    pub(crate) permission: u32,
    pub(crate) stages: Vec<StageMetadata>,
}

impl Admission {
    /// Bind complete immutable metadata to the original descriptor, retaining no tensor bytes.
    pub(crate) fn for_request(original: &CaseRequest) -> Result<Self, ValidationError> {
        let ticket = original
            .timing()
            .ok_or_else(|| invalid("admission requires lifecycle ticket"))?;
        let mut request = CaseRequest::new(
            original.case_id(),
            (original.operation_name(), original.semantic_version()),
            (original.attributes().to_vec(), vec![]),
        )
        .with_run_kind(original.run_kind())
        .with_timing(ticket);

        let outer_seed = original.seed().map(|seed| SeedMetadata {
            shape: seed.shape().iter().map(|extent| *extent as usize).collect(),
            byte_count: seed.bytes().len(),
            content_sha256: Sha256::digest(seed.bytes()),
        });

        if let Some(force) = original.force_path() {
            request = match force.configuration() {
                Some(configuration) => request.with_force_schedule(
                    (force.name(), force.version()),
                    (
                        configuration,
                        force.workers().expect("forced schedule workers"),
                    ),
                ),
                None => request.with_force_path(force.name(), force.version()),
            };
        }

        let mut permission = 2;
        let stages = if super::stages::StageSet::is_envelope(original.fixture()) {
            let stages = super::stages::StageSet::decode(original.fixture(), ticket, LIMITS)?;
            stages.validate_request(original)?;
            permission = match stages.helper_permission() {
                train_station::runtime::CpuThreading::CallerOnly => 1,
                train_station::runtime::CpuThreading::HelpersAllowed => 2,
            };

            stages
                .stages()
                .iter()
                .map(|stage| {
                    Ok(StageMetadata {
                        attributes: stage.attributes().to_vec(),
                        inputs: FixtureMetadata::from_fixture(stage.inputs())?,
                        seed: stage
                            .seed()
                            .map(FixtureMetadata::from_fixture)
                            .transpose()?,
                    })
                })
                .collect::<Result<Vec<_>, ValidationError>>()?
        } else if original.fixture().starts_with(b"TSFX") {
            vec![StageMetadata {
                attributes: original.attributes().to_vec(),
                inputs: FixtureMetadata::from_fixture(&Fixture::decode_with(
                    original.fixture(),
                    LIMITS,
                )?)?,
                seed: None,
            }]
        } else if original.fixture().is_empty() {
            Vec::new()
        } else {
            return Err(invalid("admission has no owner for this fixture encoding"));
        };

        Ok(Self {
            request,
            request_sha256: Sha256::digest(&original.encode(LIMITS)?),
            fixture_sha256: Sha256::digest(original.fixture()),
            outer_seed,
            permission,
            stages,
        })
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>, ValidationError> {
        codec::encode(self)
    }

    pub(crate) fn decode(payload: &[u8]) -> Result<Self, ValidationError> {
        codec::decode(payload)
    }

    pub(crate) fn validate(
        &self,
        registry: &super::CandidateRegistry,
        role: super::WorkerRole,
    ) -> Result<u32, ValidationError> {
        validate::run(self, registry, role)
    }
}

/// The echoed capsule hash binds every scope, budget, force, stage and input identity.
pub(crate) fn receipt(
    engine: &str,
    admission: &Admission,
    effective_workers: u32,
) -> Result<Vec<u8>, ValidationError> {
    let capsule = admission.encode()?;
    let mut bytes = b"TSAR0001".to_vec();
    codec::blob(&mut bytes, engine.as_bytes());
    bytes.extend_from_slice(&admission.request_sha256);
    bytes.extend_from_slice(&admission.fixture_sha256);
    bytes.extend_from_slice(&Sha256::digest(&capsule));
    bytes.extend_from_slice(&effective_workers.to_le_bytes());

    Ok(bytes)
}

pub(crate) fn verify_receipt(
    payload: &[u8],
    expected: (&str, &Admission, u32),
) -> Result<(), ValidationError> {
    if payload != receipt(expected.0, expected.1, expected.2)? {
        return Err(invalid(
            "admission receipt engine, request, fixture, lifecycle or budget differs",
        ));
    }
    Ok(())
}

pub(crate) fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}
