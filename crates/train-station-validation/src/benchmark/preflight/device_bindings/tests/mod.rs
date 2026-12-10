use std::collections::BTreeSet;

use super::requests;
use crate::benchmark::preflight::frozen::LIMITS;
use crate::worker::stages::StageSet;
use crate::worker::{TimingScope, TimingTicket};

#[test]
fn optional_device_selectors_bind_actual_providers_residency_and_nonunit_seeds() {
    let requests = requests().unwrap();
    assert_eq!(requests.len(), 11);

    let mut selectors = BTreeSet::new();
    for request in &requests {
        assert!(selectors.insert(request.case_id()));
        assert!(crate::developer::cuda::is_device(request));

        let ticket = request.timing().unwrap();
        let stages = StageSet::decode(request.fixture(), ticket, LIMITS).unwrap();
        stages.validate_request(request).unwrap();

        if ticket.scope() == TimingScope::ForwardBackward {
            assert_eq!(ticket.tracking(), 3);
            assert_eq!(
                &stages.stages()[0].seed().unwrap().bases()[0].bytes()[..4],
                &(-0.375f32).to_le_bytes()
            );
        }
    }

    assert_eq!(
        requests
            .iter()
            .filter(|request| crate::developer::cuda::transfer_direction(request).is_some())
            .count(),
        2
    );
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.timing().unwrap().scope() == TimingScope::ProcessCold)
            .count(),
        1
    );
}

#[test]
fn unexecuted_device_inventory_cannot_be_admitted_as_a_completed_capability() {
    let mut census = crate::benchmark::preflight::census::Census::default();
    super::resolve(&mut census).unwrap();

    assert_eq!(census.rows.len(), 11);
    assert!(census.unresolved["optional-cuda"].contains("0/11"));
    assert!(census.dispositions.is_empty());
    assert!(
        census
            .rows
            .values()
            .all(|row| !row.completed && row.backend == "cuda:0")
    );
}

#[test]
fn transfer_intake_rejects_wrong_device_missing_fence_failed_retirement_and_changed_bytes() {
    use crate::worker::{
        CompletedFacts, EncodedTensor, PublicationRole, PublicationSlot, WorkerOutcome,
    };
    for request in requests()
        .unwrap()
        .into_iter()
        .filter(|request| crate::developer::cuda::transfer_direction(request).is_some())
    {
        let ticket = request.timing().unwrap();
        let stages = StageSet::decode(request.fixture(), ticket, LIMITS).unwrap();
        let bytes = stages.stages()[0].inputs().bases()[0].bytes().to_vec();
        let upload = crate::developer::cuda::transfer_direction(&request) == Some(0);

        let slots = vec![
            PublicationSlot::new(
                (0, PublicationRole::Output, 0),
                (1, vec![17], if upload { "cuda:0" } else { "cpu" }.into()),
                Some(0),
            ),
            PublicationSlot::new(
                (0, PublicationRole::InputGradient, 0),
                (1, vec![17], if upload { "cpu" } else { "cuda:0" }.into()),
                None,
            ),
        ];

        let facts = CompletedFacts::new(ticket, vec![1], 68)
            .with_observations((1, 0), 132)
            .with_slots(slots);
        let values = vec![EncodedTensor::new(vec![17], bytes)];

        let outcome = WorkerOutcome::Completed {
            facts: facts.clone(),
            publications: values.clone(),
            paths: vec![],
        };

        super::super::execute::completed(&outcome, &request).unwrap();

        for flags in [0, 4, 128, 132 | 8, 132 | 16] {
            let outcome = WorkerOutcome::Completed {
                facts: facts.clone().with_observations((1, 0), flags),
                publications: values.clone(),
                paths: vec![],
            };
            assert!(super::super::execute::completed(&outcome, &request).is_err());
        }

        let wrong_slots = facts
            .slots()
            .iter()
            .map(|slot| {
                PublicationSlot::new(
                    (slot.stage(), slot.role(), slot.ordinal()),
                    (slot.dtype(), slot.shape().to_vec(), "wrong-device".into()),
                    slot.payload(),
                )
            })
            .collect();

        assert!(
            super::validate(&request, &facts.clone().with_slots(wrong_slots), &values).is_err()
        );

        let changed = vec![EncodedTensor::new(vec![17], vec![0; 68])];
        assert!(super::validate(&request, &facts, &changed).is_err());

        let cold =
            request.with_timing(TimingTicket::new(TimingScope::ForwardCold, 1, 1).with_tracking(0));
        assert!(stages.validate_request(&cold).is_err());
    }
}

#[test]
#[ignore = "requires independent CUDA-enabled roles, pinned native shim, driver and NVRTC"]
fn optional_device_three_roles_complete_and_strictly_replay_each_frozen_cell() {
    let requests = requests().unwrap();
    let options = crate::benchmark::preflight::tests::lifecycle_tests::options("arm-cuda");
    let mut census = crate::benchmark::preflight::census::Census::new(&options);
    super::resolve(&mut census).unwrap();
    census.finish_admission();

    assert_eq!(census.rows.len(), 11);
    assert!(census.unresolved.is_empty(), "{:?}", census.unresolved);
    assert!(census.rows.values().all(|row| row.completed));

    super::publish(&options.output, &census).unwrap();

    for original in &requests {
        let identity = &census
            .rows
            .values()
            .find(|row| row.case_id == original.case_id())
            .unwrap()
            .proof_sha256;

        let directory = options.output.join("completed").join(identity);

        crate::benchmark::preflight::replay::run(
            &directory,
            (&options.candidate, &options.reference, &options.python),
        )
        .unwrap();

        let request = crate::benchmark::preflight::execute::prepare(original).unwrap();
        let outcome = crate::benchmark::preflight::execute::reimport(
            &directory.join("candidate.bin"),
            &request,
        )
        .unwrap();
        let (facts, values) =
            crate::benchmark::preflight::execute::completed(&outcome, &request).unwrap();

        let wrong_slots = facts
            .slots()
            .iter()
            .map(|slot| {
                crate::worker::PublicationSlot::new(
                    (slot.stage(), slot.role(), slot.ordinal()),
                    (slot.dtype(), slot.shape().to_vec(), "wrong-device".into()),
                    slot.payload(),
                )
            })
            .collect();

        assert!(super::validate(&request, &facts.clone().with_slots(wrong_slots), values).is_err());

        let path = directory.join("exits.tsv");
        let original = std::fs::read_to_string(&path).unwrap();
        let changed = original.replacen("candidate\t", "libtorch\t", 1);
        std::fs::write(&path, changed).unwrap();

        assert!(
            crate::benchmark::preflight::replay::run(
                &directory,
                (&options.candidate, &options.reference, &options.python)
            )
            .is_err()
        );

        std::fs::write(path, original).unwrap();
    }
}
