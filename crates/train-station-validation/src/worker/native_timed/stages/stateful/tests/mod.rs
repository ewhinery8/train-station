use train_station::runtime::CpuThreading;

use super::super::{Prepared, Stage, StageSet};
use crate::Fixture;
use crate::worker::ffi::{ExportQuery, PART_VALUES, RunDescriptor};
use crate::worker::{
    CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket, WorkerOutcome,
};

fn staged(source: &CaseRequest, scope: TimingScope) -> (CaseRequest, Stage) {
    let stage = Stage::new(
        source.attributes().to_vec(),
        Fixture::decode(source.fixture()).unwrap(),
        None,
    );

    let ticket = TimingTicket::new(scope, 1, 2)
        .with_tracking(0)
        .with_warmup(1);
    let envelope = StageSet::new(CpuThreading::CallerOnly, vec![stage.clone()])
        .encode(ticket, ProtocolLimits::DEFAULT)
        .unwrap();

    (
        CaseRequest::new(
            "prepared-stateful-test",
            (source.operation_name(), source.semantic_version()),
            (source.attributes().to_vec(), envelope),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket),
        stage,
    )
}

fn phases(source: CaseRequest) {
    let (request, stage) = staged(&source, TimingScope::ForwardWarm);
    let owner = Prepared::new(&request, &stage, 1).unwrap();
    let query = ExportQuery {
        ordinal: 0,
        part: PART_VALUES,
    };

    let expected = owner
        .case
        .run(&RunDescriptor::forward())
        .unwrap()
        .export(query)
        .unwrap();

    assert!(
        owner
            .case
            .run(&RunDescriptor::stateful_invoke(false))
            .is_err()
    );
    assert!(owner.case.run(&RunDescriptor::stateful_observe()).is_err());

    for _ in 0..2 {
        drop(owner.case.run(&RunDescriptor::stateful_reset()).unwrap());
        let result = owner
            .case
            .run(&RunDescriptor::stateful_invoke(true))
            .unwrap();
        assert!(result.export(query).is_err());
        drop(result);

        assert!(
            owner
                .case
                .run(&RunDescriptor::stateful_invoke(true))
                .is_err()
        );
        assert_eq!(
            owner
                .case
                .run(&RunDescriptor::stateful_observe())
                .unwrap()
                .export(query)
                .unwrap(),
            expected
        );
    }

    drop(owner.case.run(&RunDescriptor::stateful_reset()).unwrap());
    drop(
        owner
            .case
            .run(&RunDescriptor::stateful_invoke(false))
            .unwrap(),
    );
    assert!(owner.case.run(&RunDescriptor::stateful_observe()).is_err());

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardCold] {
        let (request, _) = staged(&source, scope);
        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = super::run(
            &request,
            &StageSet::decode(
                request.fixture(),
                request.timing().unwrap(),
                ProtocolLimits::DEFAULT,
            )
            .unwrap(),
        )
        .unwrap()
        else {
            panic!("actual completed stateful invocation");
        };

        assert_eq!(
            facts.owner_calls(),
            &[request.timing().unwrap().iterations()]
        );
        assert_eq!(publications[0].bytes(), expected);
        assert_eq!(facts.output_bytes(), expected.len() as u64);
    }
}

#[test]
fn native_prepared_adamw_resets_exact_packets_and_rejects_wrong_lifecycle() {
    for variant in 0..3 {
        phases(crate::developer::optimizer::frozen_adamw::request(variant, 3).unwrap());
    }
}

#[test]
fn native_prepared_mlp_resets_exact_packets_and_rejects_wrong_lifecycle() {
    let (request, _) = crate::worker::timed::literal_mlp_request();
    phases(request);
}
