use std::sync::Arc;

use train_station::Tensor;
use train_station::memory::RetentionMode;
use train_station::runtime::CpuExecutionOptions;

use super::{run, runtime_for_handoff};
use crate::worker::experiment_controls::{Control, handoff_memory_policy};

#[test]
fn cache_cap_reaches_both_actual_handoff_owners_and_restores_the_default() {
    let outer = runtime_for_handoff(1, None).unwrap();
    assert!(handoff_memory_policy().is_none());

    for capacity in [64usize, 256, 512] {
        Control::CacheCap(Some(capacity << 20)).scope(&outer, || {
            let policy = handoff_memory_policy().unwrap();
            assert_eq!(policy.backing_limit(), 1 << 30);
            assert_eq!(policy.cache_limit(), capacity << 20);
            assert_eq!(policy.retention(), RetentionMode::Fixed);

            let trainer = runtime_for_handoff(1, Some(policy)).unwrap();
            let catalog = Arc::clone(trainer.catalog());
            let pool = Arc::clone(trainer.pool());

            let producer = std::thread::spawn(move || {
                let owner = train_station::Runtime::from_shared(
                    catalog,
                    Arc::clone(&pool),
                    CpuExecutionOptions::new().with_max_workers(1),
                )
                .unwrap();
                assert!(Arc::ptr_eq(owner.pool(), &pool));

                owner.enter(|| {
                    let value = Tensor::from_slice(&[1.0f32; 17]).unwrap();
                    assert_eq!(value.to_vec::<f32>().unwrap(), [1.0; 17]);
                });

                owner.memory_policy()
            });

            assert_eq!(trainer.memory_policy(), policy);
            assert_eq!(producer.join().unwrap(), policy);
            assert_eq!(
                run(vec![0.25f32; 17], (2, 1)).unwrap(),
                [0.0, 17.0, 4.25, 1.0, 1.0, 17.0, 4.25, 1.0]
            );
        });

        assert!(handoff_memory_policy().is_none());
    }

    Control::CacheCap(Some(256 << 20)).scope(&outer, || {
        assert!(handoff_memory_policy().is_some());
        Control::CacheCap(None).scope(&outer, || assert!(handoff_memory_policy().is_none()));
        assert!(handoff_memory_policy().is_some());

        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Control::CacheCap(Some(64 << 20)).scope(&outer, || panic!("aborted handoff"));
        }));
        assert!(failed.is_err());
        assert_eq!(handoff_memory_policy().unwrap().cache_limit(), 256 << 20);
    });

    assert!(handoff_memory_policy().is_none());
    assert_eq!(
        runtime_for_handoff(1, None).unwrap().memory_policy(),
        outer.memory_policy()
    );
}

#[test]
fn handoff_admission_accepts_only_exact_cache_controls_and_completes_the_transfer() {
    use crate::worker::stages::{Stage, StageSet};
    use crate::worker::{
        CandidateRegistry, CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket,
        WorkerOutcome,
    };
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let attributes: Vec<_> = [30u32, 1, 17, 1, 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let fixture = Fixture::new(
        vec![StorageBase::new(
            "source",
            vec![17],
            0.25f32.to_le_bytes().repeat(17),
        )],
        vec![FixtureTensor::new(
            "source",
            TensorLayout {
                shape: vec![17],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "source".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    let stages = StageSet::new(
        train_station::runtime::CpuThreading::HelpersAllowed,
        vec![Stage::new(attributes.clone(), fixture, None)],
    );
    let ticket = TimingTicket::new(TimingScope::ForwardCold, 1, 1).with_tracking(0);
    let request = CaseRequest::new(
        "handoff-cache-control",
        ("graph_probe", "1.0.0"),
        (
            attributes,
            stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
        ),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket);

    let registry = CandidateRegistry::seed().unwrap();

    for name in [
        "arm-cache-64",
        "arm-cache-256",
        "arm-cache-512",
        "arm-cache-control",
    ] {
        let request = request.clone().with_force_path(name, "1.0.0");
        stages.validate_request(&request).unwrap();

        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = crate::worker::probe_candidate_timed(&registry, &request).unwrap()
        else {
            panic!("actual handoff control must complete");
        };

        facts.verify(ticket).unwrap();
        assert_eq!(facts.owner_calls(), &[1]);

        let expected: Vec<_> = [0.0f64, 17.0, 4.25, 1.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();

        assert_eq!(publications[0].bytes(), expected);
    }

    for name in ["arm-shell-off", "arm-cache-65", "unowned-cache"] {
        assert!(
            stages
                .validate_request(&request.clone().with_force_path(name, "1.0.0"))
                .is_err()
        );
    }

    assert!(
        stages
            .validate_request(
                &request.with_force_schedule(("arm-cache-256", "1.0.0"), ("serial", 1))
            )
            .is_err()
    );
}
