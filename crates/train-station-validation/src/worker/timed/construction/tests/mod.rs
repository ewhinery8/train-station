use train_station::memory::MemoryPolicy;
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

use super::Source;
use crate::worker::timed::stages::{Stage, StageSet};
use crate::worker::{
    CandidateRegistry, CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn stage() -> Stage {
    let count = 8192usize;
    let bytes = (0..count)
        .flat_map(|index| {
            match index % 4 {
                0 => 0x8000_0000u32,
                1 => 0x7fc0_1234,
                2 => 1,
                _ => 0x3f80_0000,
            }
            .to_le_bytes()
        })
        .collect();

    let fixture = Fixture::new(
        vec![StorageBase::new("owning-source", vec![count], bytes)],
        vec![FixtureTensor::new(
            "owning-source",
            TensorLayout {
                shape: vec![count],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "owning-source".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    Stage::new(
        [27u32, 1, 0, count as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        fixture,
        None,
    )
}

#[test]
fn preloaded_host_import_needs_only_output_backing_and_preserves_source_bits() {
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .memory_policy(MemoryPolicy::bounded(48 * 1024, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let stage = stage();
    let expected = stage.inputs().bases()[0].bytes().to_vec();
    runtime.enter(|| {
        let mut source = Source::new(&stage).unwrap();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        let output = source.copy().unwrap();
        assert!(runtime.memory_stats().backing_charge() <= 48 * 1024);
        assert!(runtime.memory_stats().backing_charge() >= 32 * 1024);
        source.values.fill(2.0);
        drop(source);

        assert_eq!(
            output
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
            expected
        );
        drop(output);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);

        // The old source-Tensor plus destination path cannot fit this same core budget.
        let tensor_source = stage.inputs().import().unwrap();
        let read = tensor_source[0].host_read::<f32>().unwrap();
        assert_eq!(
            Tensor::from_slice(read.as_ref()).err().unwrap().kind(),
            ErrorKind::Allocation
        );
        drop(read);
        drop(tensor_source);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);

        let source = Source::new(&stage).unwrap();
        let (receipt, capture) = super::invoke(&source, (false, true)).unwrap();
        let mut observed = crate::worker::timed::BlockReceipt::new();
        observed.include(
            receipt,
            crate::worker::timed::RequiredWork::for_scope(TimingScope::ForwardWarm),
        );

        assert_eq!(
            observed.proof_flags(),
            crate::worker::timed_paths::FLAG_FENCE | crate::worker::wire::proof::RETIRED
        );
        assert_eq!(capture.unwrap().values[0].bytes(), expected);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    });
}

#[test]
fn staged_host_import_completes_warm_and_cold_with_absent_source_gradient() {
    let stage = stage();
    let expected = stage.inputs().bases()[0].bytes().to_vec();
    let registry = CandidateRegistry::seed().unwrap();

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardCold] {
        let ticket = TimingTicket::new(scope, 2, 1)
            .with_tracking(0)
            .with_warmup(1);
        let stages = StageSet::new(CpuThreading::CallerOnly, vec![stage.clone()]);
        let request = CaseRequest::new(
            "owning-import-host-source",
            ("graph_probe", "1.0.0"),
            (
                stage.attributes().to_vec(),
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
            panic!("owning import completed invocation");
        };

        assert_eq!(facts.owner_calls(), &[2]);
        assert_eq!(facts.output_bytes(), expected.len() as u64);
        assert_eq!(publications[0].bytes(), expected);
        assert_eq!(facts.slots().len(), 2);
        assert_eq!(
            facts.slots()[1].role(),
            crate::worker::PublicationRole::InputGradient
        );
        assert!(facts.slots()[1].payload().is_none());

        let backward = request
            .with_timing(TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(1));
        assert!(crate::worker::timed::execute(&registry, &backward).is_err());
    }
}

#[test]
fn tensor_builder_import_owns_only_output_backing_and_survives_host_source_drop() {
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(48 * 1024, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let original = stage();
    let mut attributes = original.attributes().to_vec();
    attributes[8..12].copy_from_slice(&4u32.to_le_bytes());
    let stage = Stage::new(attributes, original.inputs().clone(), None);

    runtime.enter(|| {
        let mut source = Source::new(&stage).unwrap();
        let expected: Vec<_> = source.values.iter().map(|value| value.to_bits()).collect();
        let output = source.copy().unwrap();

        assert!(runtime.memory_stats().backing_charge() <= 48 * 1024);
        source.values.fill(5.0);
        drop(source);

        let actual: Vec<_> = output
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(actual, expected);
        drop(output);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    });
}

#[test]
fn tensor_builder_import_serializes_completed_warm_and_cold_receipts() {
    let registry = CandidateRegistry::seed().unwrap();
    for count in [0, 1, 16, 8192] {
        for scope in [TimingScope::ForwardWarm, TimingScope::ForwardCold] {
            let request = super::smoke_request(4, count, scope);
            let outcome = crate::worker::timed::execute(&registry, &request).unwrap();
            let WorkerOutcome::Completed {
                facts,
                publications,
                ..
            } = &outcome
            else {
                panic!("TensorBuilder invocation must complete");
            };

            assert_eq!(facts.owner_calls(), &[1]);
            assert_eq!(publications[0].bytes().len(), count * 4);

            let bytes = outcome
                .encode(request.case_id(), ProtocolLimits::DEFAULT)
                .unwrap();
            let (_, payload) = crate::worker::decode_frame(&bytes).unwrap();
            let (_, decoded) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
            assert_eq!(decoded, outcome);

            let mut trailing = payload.to_vec();
            trailing.push(0);
            assert!(WorkerOutcome::decode(&trailing, ProtocolLimits::DEFAULT).is_err());
        }
    }
}

#[test]
fn owning_construction_refuses_backward_and_stateful_lifecycle_substitutions() {
    use crate::worker::{TimingMutant, TimingPattern};

    for mode in 0..=4 {
        let valid = super::smoke_request(mode, 16, TimingScope::ForwardWarm);
        let ticket = valid.timing().unwrap();
        let stages = StageSet::decode(valid.fixture(), ticket, ProtocolLimits::DEFAULT).unwrap();
        stages.validate_request(&valid).unwrap();

        for changed in [
            ticket.with_tracking(1),
            ticket.with_owners(2),
            ticket.with_mutant(TimingMutant::SkipWork),
            ticket.with_pattern(TimingPattern::AlternatingShape),
            TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0),
        ] {
            assert!(
                stages
                    .validate_request(&valid.clone().with_timing(changed))
                    .is_err()
            );
        }
    }
}
