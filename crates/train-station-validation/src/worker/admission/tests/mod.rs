//! Admission must resolve the callable and its immutable inputs without executing it.

use train_station::Tensor;
use train_station::runtime::CpuThreading;

use super::{Admission, FixtureMetadata, LIMITS, receipt, verify_receipt};
use crate::contract::{GraphWords, OperationContract, ValidationOperation};
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{
    CandidateRegistry, CaseRequest, EncodedTensor, MessageKind, RunKind, TimingPattern,
    TimingScope, TimingTicket, WorkerRole, decode_frame_with,
};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct UnexecutedAdd;

impl ValidationOperation for UnexecutedAdd {
    type Attributes = ();

    fn contract() -> OperationContract {
        OperationContract::new("add", "1.0.0")
            .dtypes(&["f32"])
            .devices(&["cpu"])
            .derivative_order(1)
    }

    fn candidate(_: &(), _: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        panic!("admission executed the numerical Add adapter")
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct UnexecutedGraph;

impl ValidationOperation for UnexecutedGraph {
    type Attributes = GraphWords;

    fn contract() -> OperationContract {
        OperationContract::new("graph_probe", "1.0.0")
            .dtypes(&["f32"])
            .devices(&["cpu"])
    }

    fn candidate(_: &GraphWords, _: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        panic!("admission executed the numerical graph adapter")
    }
}

fn registry() -> CandidateRegistry {
    let mut registry = CandidateRegistry::new();
    registry.install::<UnexecutedAdd>().unwrap();
    registry.install::<UnexecutedGraph>().unwrap();
    registry
}

fn fixture(shapes: &[Vec<usize>], tracked: bool, fill: u8) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, shape) in shapes.iter().enumerate() {
        let name = format!("input{ordinal}");
        bases.push(StorageBase::typed(
            &name,
            "f32",
            (
                shape.clone(),
                vec![fill; shape.iter().product::<usize>() * 4],
            ),
        ));

        let mut strides = vec![4; shape.len()];
        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis] as isize;
        }

        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: shape.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: (tracked && ordinal == 0).then_some(name.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn staged(operation: &str, stage: Stage, ticket: TimingTicket) -> CaseRequest {
    let attributes = stage.attributes().to_vec();
    let stages = StageSet::new(CpuThreading::CallerOnly, vec![stage]);

    CaseRequest::new(
        "admission-only-fixture",
        (operation, "1.0.0"),
        (attributes, stages.encode(ticket, LIMITS).unwrap()),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket)
}

fn add_request() -> CaseRequest {
    staged(
        "add",
        Stage::new(vec![], fixture(&[vec![16], vec![16]], false, 0xa7), None),
        TimingTicket::new(TimingScope::ForwardWarm, 2, 1).with_tracking(0),
    )
}

fn functional_request(slabs: bool, count: u32) -> CaseRequest {
    staged(
        "graph_probe",
        Stage::new(
            [36, 1, u32::from(slabs), count]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            fixture(&[vec![512, 512]], false, 0),
            None,
        ),
        TimingTicket::new(TimingScope::ForwardWarm, 2, 1).with_tracking(0),
    )
}

#[test]
fn metadata_roundtrip_admits_without_importing_inputs_or_invoking_numerical_adapters() {
    let registry = registry();
    for run_kind in [RunKind::Forward, RunKind::DispatchProof] {
        let request = add_request().with_run_kind(run_kind);
        let admission = Admission::for_request(&request).unwrap();
        assert!(admission.request.fixture().is_empty());
        let encoded = admission.encode().unwrap();
        assert!(!encoded.windows(64).any(|window| window == [0xa7; 64]));
        let (kind, payload) = decode_frame_with(&encoded, LIMITS).unwrap();
        assert_eq!(kind, MessageKind::Admission);
        let decoded = Admission::decode(payload).unwrap();
        assert_eq!(decoded, admission);

        assert_eq!(
            decoded.validate(&registry, WorkerRole::Candidate).unwrap(),
            1
        );
        assert_eq!(
            decoded.validate(&registry, WorkerRole::Candidate).unwrap(),
            1
        );
    }
}

#[test]
fn admission_requires_an_installed_typed_callable_and_valid_attributes() {
    let mut admission = Admission::for_request(&add_request()).unwrap();
    assert!(
        admission
            .validate(&CandidateRegistry::new(), WorkerRole::Candidate)
            .is_err()
    );

    admission.request = CaseRequest::new("unknown", ("missing", "1.0.0"), (vec![], vec![]))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0));
    assert!(
        admission
            .validate(&registry(), WorkerRole::Candidate)
            .is_err()
    );

    let mut malformed = Admission::for_request(&add_request()).unwrap();
    malformed.request = CaseRequest::new("bad-attributes", ("add", "1.0.0"), (vec![1], vec![]))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0));
    malformed.stages[0].attributes = vec![1];
    assert!(
        malformed
            .validate(&registry(), WorkerRole::Candidate)
            .is_err()
    );
}

#[test]
fn strict_receipt_binds_engine_original_request_fixture_capsule_lifecycle_and_workers() {
    let admission = Admission::for_request(&add_request()).unwrap();
    let encoded = receipt("candidate", &admission, 1).unwrap();
    verify_receipt(&encoded, ("candidate", &admission, 1)).unwrap();

    for engine in ["libtorch", "pytorch-python-eager"] {
        assert!(verify_receipt(&encoded, (engine, &admission, 1)).is_err());
    }
    assert!(verify_receipt(&encoded, ("candidate", &admission, 2)).is_err());

    let mut changes = vec![admission.clone(); 5];
    changes[0].request_sha256[0] ^= 1;
    changes[1].fixture_sha256[0] ^= 1;
    changes[2].stages[0].inputs.tensors[0].content_sha256[0] ^= 1;
    changes[3].request = admission
        .request
        .clone()
        .with_timing(TimingTicket::new(TimingScope::ForwardCold, 2, 1).with_tracking(0));
    changes[4].permission = 2;

    for changed in changes {
        assert!(verify_receipt(&encoded, ("candidate", &changed, 1)).is_err());
    }

    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(verify_receipt(&trailing, ("candidate", &admission, 1)).is_err());
    assert!(verify_receipt(&encoded[..encoded.len() - 1], ("candidate", &admission, 1)).is_err());
}

#[test]
fn capsule_decoder_rejects_truncation_trailing_bytes_revision_and_duplicate_ordinals() {
    let admission = Admission::for_request(&add_request()).unwrap();
    let encoded = admission.encode().unwrap();
    let (_, payload) = decode_frame_with(&encoded, LIMITS).unwrap();

    assert!(Admission::decode(&payload[..payload.len() - 1]).is_err());
    let mut changed = payload.to_vec();
    changed.push(0);
    assert!(Admission::decode(&changed).is_err());
    changed = payload.to_vec();
    changed[7] ^= 1;
    assert!(Admission::decode(&changed).is_err());

    let mut duplicate = admission.clone();
    duplicate.stages[0].inputs.ordinals = vec![0, 0];
    let encoded = duplicate.encode().unwrap();
    let (_, payload) = decode_frame_with(&encoded, LIMITS).unwrap();
    assert!(Admission::decode(payload).is_err());
}

#[test]
fn all_six_functional_capsules_resolve_without_constructing_a_parent_or_running_gradients() {
    let registry = registry();
    for slabs in [false, true] {
        for count in [1, 8, 64] {
            let admission = Admission::for_request(&functional_request(slabs, count)).unwrap();
            assert_eq!(
                admission
                    .validate(&registry, WorkerRole::Candidate)
                    .unwrap(),
                1
            );

            let bytes = admission.encode().unwrap();
            assert!(
                bytes.len() < 1024,
                "one MiB parent remains a hash-bound descriptor"
            );
        }
    }
}

#[test]
fn functional_capsule_rejects_nonzero_input_unknown_opcode_revision_and_layout() {
    let original = Admission::for_request(&functional_request(false, 1)).unwrap();
    let mut changes = vec![original.clone(); 6];
    changes[0].stages[0].inputs.tensors[0].content_sha256[0] ^= 1;
    changes[1].stages[0].inputs.tensors[0].strides = vec![4, 2048];
    changes[2].stages[0].inputs.tensors[0].shape = vec![256, 1024];
    changes[3].stages[0].attributes = [11u32, 1, 0, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    changes[4].stages[0].attributes = [36u32, 2, 0, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    changes[5].stages[0].inputs.tensors[0].offset = 4;

    for changed in &mut changes[3..5] {
        changed.request = CaseRequest::new(
            "changed-opcode",
            ("graph_probe", "1.0.0"),
            (changed.stages[0].attributes.clone(), vec![]),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(original.request.timing().unwrap());
    }

    for changed in changes {
        assert!(
            changed
                .validate(&registry(), WorkerRole::Candidate)
                .is_err()
        );
    }
}

#[test]
fn admission_rejects_incompatible_broadcast_storage_and_cotangent_metadata() {
    let original = Admission::for_request(&add_request()).unwrap();
    let mut changes = vec![original.clone(); 3];
    changes[0].stages[0].inputs.tensors[1].shape = vec![15];
    changes[1].stages[0].inputs.tensors[0].strides = vec![8];
    changes[2].stages[0].seed =
        Some(FixtureMetadata::from_fixture(&fixture(&[vec![16]], false, 0)).unwrap());

    for changed in changes {
        assert!(
            changed
                .validate(&registry(), WorkerRole::Candidate)
                .is_err()
        );
    }

    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(1);
    let good = staged(
        "add",
        Stage::new(
            vec![],
            fixture(&[vec![16], vec![16]], true, 0),
            Some(fixture(&[vec![16]], false, 0)),
        ),
        ticket,
    );
    let valid = Admission::for_request(&good).unwrap();
    assert_eq!(
        valid.validate(&registry(), WorkerRole::Candidate).unwrap(),
        1
    );

    let mut changed = valid;
    changed.stages[0].seed =
        Some(FixtureMetadata::from_fixture(&fixture(&[vec![15]], false, 0)).unwrap());

    assert!(
        changed
            .validate(&registry(), WorkerRole::Candidate)
            .is_err()
    );
}

#[test]
fn functional_admission_rejects_cold_outer_gradient_fanout_force_and_changed_pattern() {
    let original = Admission::for_request(&functional_request(false, 1)).unwrap();
    let mut changes = vec![original.clone(); 5];
    changes[0].request = original
        .request
        .clone()
        .with_timing(TimingTicket::new(TimingScope::ForwardCold, 2, 1).with_tracking(0));
    changes[1].stages[0].seed = Some(original.stages[0].inputs.clone());
    changes[2].request = original
        .request
        .clone()
        .with_timing(original.request.timing().unwrap().with_owners(2));
    changes[3].request = original
        .request
        .clone()
        .with_force_path("nonexistent-kernel", "1.0.0");
    changes[4].request = original.request.clone().with_timing(
        original
            .request
            .timing()
            .unwrap()
            .with_pattern(TimingPattern::AlternatingShape),
    );

    for changed in changes {
        assert!(
            changed
                .validate(&registry(), WorkerRole::Candidate)
                .is_err()
        );
    }
}

#[test]
fn admission_rejects_unknown_forced_schedule_outer_seed_and_missing_lifecycle() {
    let original = add_request();
    let mut admission = Admission::for_request(&original).unwrap();
    admission.request = admission
        .request
        .with_force_schedule(("missing-kernel", "1.0.0"), ("missing-schedule", 1));

    assert!(
        admission
            .validate(&registry(), WorkerRole::Candidate)
            .is_err()
    );

    let literal = CaseRequest::new(
        "forward-with-outer-seed",
        ("add", "1.0.0"),
        (
            vec![],
            fixture(&[vec![16], vec![16]], false, 0)
                .encode_with(LIMITS)
                .unwrap(),
        ),
    )
    .with_timing(TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0))
    .with_seed(EncodedTensor::new(vec![16], vec![0; 64]));
    let admission = Admission::for_request(&literal).unwrap();

    assert!(
        admission
            .validate(&registry(), WorkerRole::Candidate)
            .is_err()
    );
    assert!(
        Admission::for_request(&CaseRequest::new(
            "no-ticket",
            ("add", "1.0.0"),
            (vec![], vec![])
        ))
        .is_err()
    );
}
