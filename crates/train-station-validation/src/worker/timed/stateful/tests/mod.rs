use train_station::runtime::CpuThreading;

use crate::Fixture;
use crate::contract::GraphWords;
use crate::worker::timed::stages::{Stage, StageSet};
use crate::worker::{
    CandidateRegistry, CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket,
    WorkerOutcome,
};

#[test]
#[cfg(feature = "libtorch-reference")]
fn legacy_literal_workload_binds_prepared_inputs_and_preserves_the_lifecycle() {
    let (source, spec) = crate::worker::timed::inputs::literal_mlp_request();
    let fixture = Fixture::decode(source.fixture()).unwrap();
    for scope in [
        crate::ml_workload::Scope::Update,
        crate::ml_workload::Scope::Forward,
        crate::ml_workload::Scope::ForwardBackward,
    ] {
        let request = CaseRequest::new(
            source.case_id(),
            (source.operation_name(), source.semantic_version()),
            (
                crate::ml_workload::words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
                source.fixture().to_vec(),
            ),
        )
        .with_timing(source.timing().unwrap())
        .with_run_kind(RunKind::DispatchProof);

        let prepared = super::prepared_literal(&request).unwrap().unwrap();
        assert_eq!(prepared.case_id(), request.case_id());
        assert_eq!(prepared.attributes(), request.attributes());
        assert_eq!(prepared.run_kind(), request.run_kind());
        assert_eq!(prepared.timing(), request.timing());

        let stages = StageSet::decode(
            prepared.fixture(),
            prepared.timing().unwrap(),
            ProtocolLimits::DEFAULT,
        )
        .unwrap();
        assert_eq!(stages.stages()[0].inputs(), &fixture);

        assert!(super::prepared_literal(&prepared).unwrap().is_none());
        assert!(
            super::prepared_literal(&request.clone().with_force_path("absent", "1.0.0")).is_err()
        );

        let outcome =
            crate::worker::probe_candidate_timed(&CandidateRegistry::seed().unwrap(), &request)
                .unwrap();
        let WorkerOutcome::Completed { facts, .. } = outcome else {
            panic!("legacy literal proof must complete its prepared invocation");
        };
        facts.verify(request.timing().unwrap()).unwrap();
    }
}

#[test]
fn candidate_prepared_stateful_counts_real_calls_and_retires_both_lifecycles() {
    let source = crate::developer::optimizer::frozen_adamw::request(1, 3).unwrap();
    let fixture = Fixture::decode(source.fixture()).unwrap();
    let inputs = fixture.import().unwrap();
    let expected = crate::developer::optimizer::frozen_adamw::apply(
        &inputs,
        &GraphWords::decode(source.attributes()).unwrap(),
    )
    .unwrap()
    .to_vec::<i64>()
    .unwrap()
    .into_iter()
    .flat_map(i64::to_le_bytes)
    .collect::<Vec<_>>();

    let registry = CandidateRegistry::seed().unwrap();

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardCold] {
        let ticket = TimingTicket::new(scope, 2, 1)
            .with_tracking(0)
            .with_warmup(1);

        let stages = StageSet::new(
            CpuThreading::CallerOnly,
            vec![Stage::new(
                source.attributes().to_vec(),
                fixture.clone(),
                None,
            )],
        );

        let request = CaseRequest::new(
            "candidate-prepared-stateful",
            ("graph_probe", "1.0.0"),
            (
                source.attributes().to_vec(),
                stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
            ),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);

        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = crate::worker::timed::execute(&registry, &request).unwrap()
        else {
            panic!("actual completed stateful work");
        };

        assert_eq!(facts.owner_calls(), &[ticket.iterations()]);
        assert_eq!(publications[0].bytes(), expected);
        assert_eq!(
            facts.flags()
                & (crate::worker::timed_paths::FLAG_FENCE | crate::worker::wire::proof::RETIRED),
            crate::worker::timed_paths::FLAG_FENCE | crate::worker::wire::proof::RETIRED
        );
        assert_eq!(facts.slots().len(), 61);
        assert!(
            facts.slots()[1..]
                .iter()
                .all(|slot| slot.payload().is_none())
        );

        let mismatched = request
            .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(1));
        assert!(crate::worker::timed::execute(&registry, &mismatched).is_err());
    }
}

#[test]
fn prepared_class_workload_replays_both_lifecycles_and_refuses_outer_backward() {
    use crate::ml_workload::{
        ClassSpec, ElementType, Precision, Workload, WorkloadSpec, words_to_bytes,
    };
    use crate::{FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};
    use train_station_examples::optimizers::SgdSettings;

    let spec = WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::ClassLoss(ClassSpec {
            batch: 2,
            classes: 3,
            weights: false,
            ignore_index: None,
            smoothing: 0.1,
            settings: SgdSettings {
                learning_rate: 0.01,
                momentum: 0.9,
                nesterov: false,
            },
        }),
    };

    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (ordinal, input) in spec.input_specs().into_iter().enumerate() {
        let id = format!("cold-class-{ordinal}");
        let count = input.shape.iter().product::<usize>();
        let (dtype, width, bytes) = match input.element {
            ElementType::F32 => (
                "f32",
                4isize,
                (0..count)
                    .flat_map(|index| (index as f32 * 0.125 - 0.25).to_le_bytes())
                    .collect(),
            ),
            ElementType::I64 => (
                "i64",
                8isize,
                (0..count)
                    .flat_map(|index| ((index + ordinal) as i64 % 3).to_le_bytes())
                    .collect(),
            ),
            ElementType::Bool => unreachable!("class loss has no Boolean input"),
        };

        let mut strides = vec![width; input.shape.len()];
        for axis in (1..strides.len()).rev() {
            strides[axis - 1] = strides[axis] * input.shape[axis] as isize;
        }

        bases.push(StorageBase::typed(&id, dtype, (input.shape.clone(), bytes)));
        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: input.shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    let fixture = Fixture::new(bases, tensors);
    let attributes = words_to_bytes(&spec.to_words().unwrap());
    let source = CaseRequest::new(
        "cold-class-ordinary",
        ("graph_probe", "1.0.0"),
        (attributes.clone(), fixture.encode().unwrap()),
    );
    assert!(super::is_prepared_stateful(&source));

    let expected = crate::ml_workload::apply(
        &GraphWords::decode(&attributes).unwrap(),
        &fixture.import().unwrap(),
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap()
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect::<Vec<_>>();

    for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
        let ticket = TimingTicket::new(scope, 2, 1).with_tracking(0);

        let stages = StageSet::new(
            CpuThreading::CallerOnly,
            vec![Stage::new(attributes.clone(), fixture.clone(), None)],
        );

        let request = CaseRequest::new(
            "cold-class-ordinary",
            ("graph_probe", "1.0.0"),
            (
                attributes.clone(),
                stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
            ),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);

        let registry = CandidateRegistry::seed().unwrap();
        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = crate::worker::timed::execute(&registry, &request).unwrap()
        else {
            panic!("completed ordinary cold class work");
        };
        assert_eq!(facts.owner_calls(), &[2]);
        assert_eq!(publications[0].bytes(), expected);

        let mismatched = request
            .clone()
            .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(1));
        assert!(crate::worker::timed::execute(&registry, &mismatched).is_err());

        #[cfg(feature = "libtorch-reference")]
        {
            let WorkerOutcome::Outputs(expected) =
                crate::worker::probe_native_case(&source, ProtocolLimits::DEFAULT).unwrap()
            else {
                panic!("ordinary native class output");
            };
            let WorkerOutcome::Completed {
                facts,
                publications,
                ..
            } = crate::worker::probe_native_timed(&request).unwrap()
            else {
                panic!("completed ordinary native cold class work");
            };
            assert_eq!(facts.owner_calls(), &[2]);
            assert_eq!(publications[0], expected[0]);
            assert!(crate::worker::probe_native_timed(&mismatched).is_err());
        }
    }
}
