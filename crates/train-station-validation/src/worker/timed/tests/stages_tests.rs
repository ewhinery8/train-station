use train_station::runtime::CpuThreading;

use super::super::stages::{Stage, StageSet};
use crate::worker::{
    CandidateRegistry, CaseRequest, ProtocolLimits, PublicationRole, RunKind, TimingPattern,
    TimingScope, TimingTicket, WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn tensor(name: &str, tracked: bool, transpose: bool) -> FixtureTensor {
    FixtureTensor::new(
        name,
        TensorLayout {
            shape: if transpose { vec![3, 2] } else { vec![2, 3] },
            byte_strides: if transpose { vec![8, 24] } else { vec![24, 8] },
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: name.to_string(),
            leaf_id: tracked.then(|| name.to_string()),
            view_recipe: if transpose {
                ViewRecipe::Transpose { dim0: 0, dim1: 1 }
            } else {
                ViewRecipe::Identity
            },
        },
    )
}

fn fixture(tracked: bool, transpose: bool, first: f64) -> Fixture {
    Fixture::new(
        vec![
            StorageBase::typed(
                "left",
                "f64",
                (
                    vec![2, 3],
                    (0..6)
                        .flat_map(|index| (first + f64::from(index)).to_le_bytes())
                        .collect(),
                ),
            ),
            StorageBase::typed("right", "f64", (vec![2, 3], 2.0f64.to_le_bytes().repeat(6))),
        ],
        vec![
            tensor("left", tracked, transpose),
            tensor("right", tracked, transpose),
        ],
    )
}

fn seed() -> Fixture {
    let values = [-0.375f64, -0.25, -0.125, 0.0, 0.125, 0.375];

    Fixture::new(
        vec![StorageBase::typed(
            "seed",
            "f64",
            (
                vec![3, 2],
                values.into_iter().flat_map(f64::to_le_bytes).collect(),
            ),
        )],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape: vec![3, 2],
                byte_strides: vec![16, 8],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

fn request(stages: &StageSet, ticket: TimingTicket) -> CaseRequest {
    CaseRequest::new(
        "immutable-proof",
        ("mul", "1.0.0"),
        (
            vec![],
            stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
        ),
    )
    .with_timing(ticket)
    .with_run_kind(RunKind::DispatchProof)
}

#[test]
fn staged_transport_preserves_negotiated_limits_for_inputs_seeds_and_inner_requests() {
    let elements = ProtocolLimits::DEFAULT.max_fixture_bytes() / 4 + 1;

    let fixture = Fixture::new(
        vec![StorageBase::new(
            "large",
            vec![elements],
            0.25f32.to_le_bytes().repeat(elements),
        )],
        vec![FixtureTensor::new(
            "large",
            TensorLayout {
                shape: vec![elements],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "large".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    assert!(fixture.encode().is_err());
    let stage = Stage::new(vec![], fixture.clone(), Some(fixture));
    let parent = CaseRequest::new("large-stage", ("mul", "1.0.0"), (vec![], vec![]));
    let inner = stage.request(&parent).unwrap();

    assert_eq!(
        Fixture::decode_with(inner.fixture(), super::super::stages::LIMITS).unwrap(),
        *stage.inputs()
    );

    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1);
    let stages = StageSet::new(CpuThreading::CallerOnly, vec![stage]);
    assert!(stages.encode(ticket, ProtocolLimits::DEFAULT).is_err());
    let bytes = stages.encode(ticket, super::super::stages::LIMITS).unwrap();
    assert_eq!(
        StageSet::decode(&bytes, ticket, super::super::stages::LIMITS).unwrap(),
        stages
    );

    assert!(
        StageSet::decode(
            &bytes,
            ticket,
            super::super::stages::LIMITS.with_max_fixture_bytes(bytes.len() - 1)
        )
        .is_err()
    );
}

#[test]
fn immutable_stage_wire_refuses_bad_version_permission_count_order_truncation_and_seed() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 4).with_tracking(0);

    let stages = StageSet::new(
        CpuThreading::CallerOnly,
        vec![Stage::new(vec![], fixture(false, false, 1.0), None)],
    );

    let bytes = stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap();
    assert_eq!(
        StageSet::decode(&bytes, ticket, ProtocolLimits::DEFAULT).unwrap(),
        stages
    );

    for (offset, value) in [(4, 2u32), (8, 0), (8, 3), (8, 4), (12, 2), (16, 1)] {
        let mut fault = bytes.clone();
        fault[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(StageSet::decode(&fault, ticket, ProtocolLimits::DEFAULT).is_err());
    }

    for length in [0, 4, 8, 19, bytes.len() - 1] {
        assert!(StageSet::decode(&bytes[..length], ticket, ProtocolLimits::DEFAULT).is_err());
    }

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(StageSet::decode(&trailing, ticket, ProtocolLimits::DEFAULT).is_err());

    assert!(
        StageSet::decode(
            &bytes,
            ticket,
            ProtocolLimits::DEFAULT.with_max_fixture_bytes(bytes.len() - 1)
        )
        .is_err()
    );

    let wrong_seed = StageSet::new(
        CpuThreading::HelpersAllowed,
        vec![Stage::new(
            vec![],
            fixture(false, false, 1.0),
            Some(fixture(false, false, 1.0)),
        )],
    );
    assert!(wrong_seed.encode(ticket, ProtocolLimits::DEFAULT).is_err());
}

#[test]
fn immutable_stages_preserve_caller_only_alternating_inputs_and_reset_capture_ordinals() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 4)
        .with_warmup(1)
        .with_tracking(0)
        .with_pattern(TimingPattern::AlternatingEqualShape)
        .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]));
    let stages = StageSet::new(
        CpuThreading::CallerOnly,
        vec![
            Stage::new(vec![], fixture(false, false, 1.0), None),
            Stage::new(vec![], fixture(false, false, 101.0), None),
        ],
    );

    let request = request(&stages, ticket);

    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = super::super::execute(&CandidateRegistry::seed().unwrap(), &request).unwrap()
    else {
        panic!("immutable proof returned timing");
    };

    facts.verify(ticket).unwrap();
    facts.verify_publications(&publications).unwrap();
    assert_eq!(facts.effective_workers(), 1);
    assert_eq!(facts.owner_calls(), [2]);
    assert_eq!(publications.len(), 2);

    for (ordinal, first) in [2.0f64, 202.0].into_iter().enumerate() {
        assert_eq!(
            f64::from_le_bytes(publications[ordinal].bytes()[..8].try_into().unwrap()).to_bits(),
            first.to_bits()
        );

        let slots: Vec<_> = facts
            .slots()
            .iter()
            .filter(|slot| slot.stage() == ordinal as u32)
            .collect();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0].role(), PublicationRole::Output);
        assert!(
            slots[1..]
                .iter()
                .all(|slot| slot.role() == PublicationRole::InputGradient
                    && slot.payload().is_none())
        );
    }
}

#[test]
fn immutable_f64_seeded_lifecycles_keep_transposed_storage_roots_and_explicit_absence() {
    let registry = CandidateRegistry::seed().unwrap();

    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let ticket = TimingTicket::new(scope, 2, 4)
            .with_warmup(1)
            .with_tracking(3)
            .with_shape((2, [3, 2, 1]), (2, [3, 2, 1]));

        let stages = StageSet::new(
            CpuThreading::CallerOnly,
            vec![Stage::new(
                vec![],
                fixture(true, true, 1.0 + 2.0f64.powi(-40)),
                Some(seed()),
            )],
        );

        let request = request(&stages, ticket);

        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = super::super::execute(&registry, &request).unwrap()
        else {
            panic!("seeded proof returned timing");
        };

        facts.verify(ticket).unwrap();
        facts.verify_publications(&publications).unwrap();
        assert_eq!(facts.effective_workers(), 1);
        assert_eq!(facts.slots().len(), 3);
        assert_eq!(facts.slots()[1].shape(), [2, 3]);
        assert_eq!(facts.slots()[2].shape(), [2, 3]);

        let expected = [-0.75f64, -0.25, 0.25, -0.5, 0.0, 0.75];
        assert_eq!(
            publications[1].bytes(),
            expected
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>()
        );

        assert!(
            publications[2]
                .bytes()
                .as_chunks::<8>()
                .0
                .iter()
                .any(|word| f64::from_le_bytes(*word) == -0.375 * (1.0 + 2.0f64.powi(-40)))
        );
    }
}

#[test]
fn immutable_cold_stage_imports_admitted_typed_inputs_with_independent_caller_permission() {
    let ticket = TimingTicket::new(TimingScope::ForwardCold, 2, 4)
        .with_warmup(1)
        .with_tracking(0)
        .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]));
    let fixture = fixture(false, false, 1.0 + 2.0f64.powi(-40));

    let stages = StageSet::new(
        CpuThreading::CallerOnly,
        vec![Stage::new(vec![], fixture.clone(), None)],
    );

    let request = request(&stages, ticket);
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = super::super::execute(&CandidateRegistry::seed().unwrap(), &request).unwrap()
    else {
        panic!("cold stage returned timing");
    };

    facts.verify(ticket).unwrap();
    facts.verify_publications(&publications).unwrap();
    assert_eq!(facts.owner_calls(), [2]);
    assert_eq!(facts.effective_workers(), 1);
    assert_eq!(facts.output_bytes(), 48);
    assert_eq!(publications.len(), 1);
    assert_eq!(
        f64::from_le_bytes(publications[0].bytes()[..8].try_into().unwrap()).to_bits(),
        (2.0 * (1.0 + 2.0f64.powi(-40))).to_bits()
    );

    assert_eq!(
        StageSet::decode(request.fixture(), ticket, ProtocolLimits::DEFAULT)
            .unwrap()
            .stages()[0]
            .inputs(),
        &fixture
    );
}

#[test]
fn immutable_alternation_refuses_scopes_without_stage_work_and_incomplete_capture_tables() {
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_tracking(0)
        .with_pattern(TimingPattern::AlternatingEqualShape);

    let stages = StageSet::new(
        CpuThreading::CallerOnly,
        vec![
            Stage::new(vec![], fixture(false, false, 1.0), None),
            Stage::new(vec![], fixture(false, false, 101.0), None),
        ],
    );

    for scope in [
        TimingScope::ForwardCold,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let fault = TimingTicket::new(scope, 1, 1)
            .with_tracking(0)
            .with_pattern(TimingPattern::AlternatingEqualShape);
        assert!(stages.validate_request(&request(&stages, fault)).is_err());
    }

    let copy = CaseRequest::new(
        "copy-stage-fault",
        ("copy", "1.0.0"),
        (
            vec![],
            stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
        ),
    )
    .with_timing(ticket)
    .with_run_kind(RunKind::DispatchProof);
    assert!(stages.validate_request(&copy).is_err());

    let mismatched = StageSet::new(
        CpuThreading::CallerOnly,
        vec![
            Stage::new(vec![], fixture(false, false, 1.0), None),
            Stage::new(vec![], Fixture::new(vec![], vec![]), None),
        ],
    );

    assert!(
        mismatched
            .validate_request(&request(&mismatched, ticket))
            .is_err()
    );

    assert!(stages.validate_capture(&[]).is_err());

    let registry = CandidateRegistry::seed().unwrap();
    let WorkerOutcome::Completed { facts, .. } =
        super::super::execute(&registry, &request(&stages, ticket)).unwrap()
    else {
        panic!("stage control did not complete");
    };

    stages.validate_capture(facts.slots()).unwrap();
    assert!(stages.validate_capture(&facts.slots()[..3]).is_err());
    assert!(stages.validate_capture(&facts.slots()[..5]).is_err());
}
