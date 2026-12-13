use train_station::runtime::CpuThreading;

use super::{Prepared, RunDescriptor, Stage, StageSet};
use crate::worker::ffi::{ExportQuery, PART_METADATA, PART_VALUES};
use crate::worker::{
    CaseRequest, ProtocolLimits, PublicationRole, RunKind, TimingPattern, TimingScope,
    TimingTicket, WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(shape: &[usize], values: &[f32], (tracked, name): (bool, &str)) -> Fixture {
    let mut stride = 4isize;
    let mut strides = Vec::new();
    for &dim in shape.iter().rev() {
        strides.push(stride);
        stride *= dim as isize;
    }
    strides.reverse();

    Fixture::new(
        vec![StorageBase::new(
            name,
            shape.to_vec(),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )],
        vec![FixtureTensor::new(
            name,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: tracked.then(|| name.into()),
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

fn stage(shape: &[usize], backward: bool) -> Stage {
    let left = fixture(shape, &[-2., -1., 0., 1., 2., 3.], (backward, "left"));
    let right = fixture(shape, &[1., 2., 3., 4., 5., 6.], (false, "right"));

    let inputs = Fixture::new(
        left.bases().iter().chain(right.bases()).cloned().collect(),
        left.tensors()
            .iter()
            .chain(right.tensors())
            .cloned()
            .collect(),
    );

    let seed = backward.then(|| fixture(shape, &[-1., 0., 2., -3., 4., -5.], (false, "seed")));
    Stage::new(Vec::new(), inputs, seed)
}

fn request(scope: TimingScope, alternating: bool) -> CaseRequest {
    let backward = matches!(
        scope,
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );

    let ticket = TimingTicket::new(scope, 2, 4)
        .with_warmup(1)
        .with_tracking(u8::from(backward))
        .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]))
        .with_pattern(if alternating {
            TimingPattern::AlternatingShape
        } else {
            TimingPattern::Repeated
        });

    let mut stages = vec![stage(&[2, 3], backward)];
    if alternating {
        stages.push(stage(&[3, 2], backward));
    }

    let fixture = StageSet::new(CpuThreading::CallerOnly, stages)
        .encode(ticket, ProtocolLimits::DEFAULT)
        .unwrap();

    CaseRequest::new(
        "native-shared-stages",
        ("mul", "1.0.0"),
        (Vec::new(), fixture),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket)
}

#[test]
fn shared_stages_capture_signed_gradients_absence_and_actual_caller_only_grant() {
    for scope in [
        TimingScope::ForwardWarm,
        TimingScope::ForwardCold,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let request = request(scope, false);
        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = super::super::run_timed(&request).unwrap()
        else {
            panic!("proof returned timing")
        };

        facts.verify(request.timing().unwrap()).unwrap();
        facts.verify_publications(&publications).unwrap();
        assert_eq!(facts.effective_workers(), 1);
        assert_eq!(
            publications[0].bytes(),
            [-2f32, -2., 0., 4., 10., 18.]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        );

        if publications.len() > 1 {
            assert_eq!(facts.slots()[1].role(), PublicationRole::InputGradient);
            assert_eq!(facts.slots()[1].ordinal(), 0);
            assert_eq!(facts.slots()[2].ordinal(), 1);
            assert_eq!(facts.slots()[2].payload(), None);
            assert_eq!(
                publications[1].bytes(),
                [-1f32, 0., 6., -12., 20., -30.]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>()
            );
        }
    }

    let request = request(TimingScope::ForwardWarm, true);
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = super::super::run_timed(&request).unwrap()
    else {
        panic!("proof returned timing")
    };

    assert_eq!(
        facts
            .slots()
            .iter()
            .map(|slot| slot.stage())
            .collect::<Vec<_>>(),
        [0, 0, 0, 1, 1, 1]
    );
    assert_eq!(publications[0].shape(), [2, 3]);
    assert_eq!(publications[1].shape(), [3, 2]);
}

#[test]
fn explicit_seed_preparation_rejects_shape_and_timed_values_stay_disabled() {
    let request = request(TimingScope::ForwardBackward, false);
    let stage = stage(&[2, 3], true);
    let prepared = Prepared::new(&request, &stage, 1).unwrap();
    prepared.prepare(RunDescriptor::prepare_tracked()).unwrap();
    let result = prepared
        .case
        .run(&RunDescriptor::forward_backward_timed().completed(false))
        .unwrap();

    assert!(
        result
            .export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA
            })
            .is_ok()
    );
    assert!(
        result
            .export(ExportQuery {
                ordinal: 0,
                part: PART_VALUES
            })
            .is_err()
    );

    let captured = prepared
        .case
        .run(&RunDescriptor::forward_backward_timed().completed(true))
        .unwrap();
    assert!(
        captured
            .export(ExportQuery {
                ordinal: 1,
                part: PART_VALUES
            })
            .is_ok()
    );

    let mut malformed = stage.clone();
    malformed = Stage::new(
        malformed.attributes().to_vec(),
        malformed.inputs().clone(),
        Some(fixture(&[3, 2], &[1.; 6], (false, "seed"))),
    );

    let prepared = Prepared::new(&request, &malformed, 1).unwrap();
    assert!(prepared.prepare(RunDescriptor::prepare_tracked()).is_err());
}

fn widen(fixture: &Fixture) -> Fixture {
    Fixture::new(
        fixture
            .bases()
            .iter()
            .map(|base| {
                StorageBase::typed(
                    base.id(),
                    "f64",
                    (
                        base.shape().to_vec(),
                        base.bytes()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .flat_map(|word| f64::from(f32::from_le_bytes(*word)).to_le_bytes())
                            .collect(),
                    ),
                )
            })
            .collect(),
        fixture
            .tensors()
            .iter()
            .map(|tensor| {
                FixtureTensor::new(
                    tensor.name(),
                    TensorLayout {
                        shape: tensor.shape().to_vec(),
                        byte_strides: tensor
                            .byte_strides()
                            .iter()
                            .map(|stride| stride * 2)
                            .collect(),
                        byte_offset: tensor.byte_offset() * 2,
                    },
                    TensorIdentity {
                        base_id: tensor.base_id().into(),
                        leaf_id: tensor.leaf_id().map(str::to_string),
                        view_recipe: tensor.view_recipe().clone(),
                    },
                )
            })
            .collect(),
    )
}

#[test]
fn typed_f64_cotangent_is_preserved_and_mixed_seed_dtype_is_rejected() {
    let original = request(TimingScope::ForwardBackward, false);
    let source = stage(&[2, 3], true);
    let mixed = Stage::new(
        Vec::new(),
        source.inputs().clone(),
        Some(widen(source.seed().unwrap())),
    );

    let value = Prepared::new(&original, &mixed, 1).unwrap();
    assert!(value.prepare(RunDescriptor::prepare_tracked()).is_err());

    let stage = Stage::new(
        Vec::new(),
        widen(source.inputs()),
        Some(widen(source.seed().unwrap())),
    );
    let envelope = StageSet::new(CpuThreading::CallerOnly, vec![stage])
        .encode(original.timing().unwrap(), ProtocolLimits::DEFAULT)
        .unwrap();
    let request = CaseRequest::new(original.case_id(), ("mul", "1.0.0"), (Vec::new(), envelope))
        .with_timing(original.timing().unwrap())
        .with_run_kind(RunKind::DispatchProof);
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = super::super::run_timed(&request).unwrap()
    else {
        panic!("proof returned timing")
    };

    assert_eq!(facts.slots()[0].dtype(), 4);
    assert_eq!(facts.slots()[1].dtype(), 4);
    assert_eq!(
        publications[1].bytes(),
        [-1f64, 0., 6., -12., 20., -30.]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
}
