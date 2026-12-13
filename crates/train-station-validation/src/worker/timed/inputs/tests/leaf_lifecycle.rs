use super::super::{materialize, operands_from};
use crate::worker::{
    CandidateRegistry, CaseRequest, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
};

fn request(length: usize, mode: u32, state: u32) -> CaseRequest {
    let bases = (0..3)
        .map(|index| {
            crate::StorageBase::new(
                format!("leaf-{index}"),
                vec![length],
                (0..length)
                    .flat_map(|position| (((position % 4) as f32 - 1.5) * 0.5).to_le_bytes())
                    .collect(),
            )
        })
        .collect();
    let tensors = (0..3)
        .map(|index| {
            let id = format!("leaf-{index}");
            crate::FixtureTensor::new(
                id.clone(),
                crate::TensorLayout {
                    shape: vec![length],
                    byte_strides: vec![4],
                    byte_offset: 0,
                },
                crate::TensorIdentity {
                    base_id: id,
                    leaf_id: None,
                    view_recipe: crate::ViewRecipe::Identity,
                },
            )
        })
        .collect();
    CaseRequest::new(
        "leaf-unit",
        ("graph_probe", "1.0.0"),
        (
            [22, mode, state]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            crate::Fixture::new(bases, tensors).encode().unwrap(),
        ),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
            .with_tracking(0)
            .with_shape((1, [length as u32, 1, 1]), (0, [1, 1, 1])),
    )
}

#[test]
fn leaf_lifecycle_literal_intake_and_unsupported_native_prework_gate() {
    let registry = CandidateRegistry::seed().unwrap();
    let request = request(17, 1, 0);
    let ticket = request.timing().unwrap();
    let operands = operands_from(&registry, &request, ticket).unwrap();
    let tensors = materialize(&operands).unwrap();
    let fixture = crate::Fixture::decode(request.fixture()).unwrap();
    for (tensor, base) in tensors.iter().zip(fixture.bases()) {
        let bytes: Vec<_> = tensor
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(bytes, base.bytes());
    }
    assert!(
        super::super::literal_workload_fixture(&request, ticket)
            .unwrap_err()
            .to_string()
            .contains("candidate-only")
    );
    for bad in [
        ticket.with_tracking(1),
        ticket.with_owners(2),
        ticket.with_pattern(TimingPattern::Transposed),
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0),
        ticket.with_shape((1, [16, 1, 1]), (0, [1, 1, 1])),
    ] {
        assert!(operands_from(&registry, &request, bad).is_err());
    }
    assert!(
        operands_from(
            &registry,
            &request.clone().with_run_kind(RunKind::Vjp),
            ticket
        )
        .is_err()
    );
    for (mode, state) in [(8, 0), (0, 4)] {
        let bad = self::request(17, mode, state);
        assert!(operands_from(&registry, &bad, ticket).is_err());
    }
    for fixture in [
        crate::Fixture::new(
            fixture.bases()[..2].to_vec(),
            fixture.tensors()[..2].to_vec(),
        ),
        fixture.clone().with_reversed_last_axis(0),
        fixture.with_output_ordinals(vec![1]),
    ] {
        let bad = CaseRequest::new(
            "bad-leaf-fixture",
            ("graph_probe", "1.0.0"),
            (request.attributes().to_vec(), fixture.encode().unwrap()),
        );
        assert!(operands_from(&registry, &bad, ticket).is_err());
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn leaf_lifecycle_retires_live_bytes_and_reservations_after_real_finish() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut values_by_case = std::collections::HashMap::new();
    for workers in [1, 4] {
        let runtime = super::super::super::runtime_for(workers).unwrap();
        let mut maximum_admitted = 0;
        let mut highwater = 0;
        let mut retained_highwater = 0;
        runtime.enter(|| {
            for length in [0, 1, 17, 65537, 17, 1] {
                for mode in 0..8 {
                    for state in 0..4 {
                        let request = request(length, mode, state);
                        let operands =
                            operands_from(&registry, &request, request.timing().unwrap()).unwrap();
                        let tensors = materialize(&operands).unwrap();
                        let initial = runtime.memory_stats().requested_live_bytes();
                        let words =
                            crate::contract::GraphWords::decode(request.attributes()).unwrap();
                        let output = runtime
                            .with_dispatch_trace(64, || {
                                crate::contract::leaf_lifecycle::apply(&tensors, &words)
                            })
                            .unwrap();
                        for path in runtime.selected_paths() {
                            assert!(path.workers() <= workers);
                            maximum_admitted = maximum_admitted.max(path.workers());
                        }
                        let values = output
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>();
                        let previous = values_by_case
                            .entry((length, mode, state))
                            .or_insert_with(|| values.clone());
                        assert_eq!(
                            previous, &values,
                            "actual runtime budget changes no output bit"
                        );
                        let retained_fault = output.clone();
                        let iteration = super::super::super::Iteration::new(
                            vec![output],
                            super::super::super::IterationReceipt::forward(false),
                        );
                        let receipt =
                            super::super::super::finish(TimingMutant::None, iteration).unwrap();
                        assert!(receipt.evaluation_observed());
                        assert_ne!(
                            runtime.memory_stats().requested_live_bytes(),
                            initial,
                            "retained output fault must be visible"
                        );
                        drop(retained_fault);
                        let stats = runtime.memory_stats();
                        highwater = highwater.max(stats.backing_charge());
                        assert_eq!(stats.requested_live_bytes(), initial);
                        assert_eq!(
                            stats.backing_charge(),
                            stats.installed_backing(),
                            "no outstanding reservation"
                        );
                        assert!(stats.cached_charge() <= stats.installed_backing());
                        assert!(
                            stats.backing_charge() < 32 * 1024 * 1024,
                            "bounded fixture backing"
                        );
                        drop(tensors);
                        let retired = runtime.memory_stats();
                        assert_eq!(retired.requested_live_bytes(), 0);
                        assert_eq!(retired.backing_charge(), retired.installed_backing());
                        retained_highwater = retained_highwater.max(retired.cached_charge());
                    }
                }
            }
        });
        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        println!(
            "leaf_lifecycle_accounting\tbudget={workers}\tmaximum_admitted={maximum_admitted}\tmaximum_backing={highwater}\tmaximum_post_run_cached_charge={retained_highwater}\tpost_live=0\tpost_reserved=0\tpost_trim=0"
        );
    }
}

#[test]
fn leaf_lifecycle_real_cold_warm_clocks_reject_work_and_fence_faults() {
    let registry = CandidateRegistry::seed().unwrap();
    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardCold] {
        for mode in [0, 1, 2, 3, 4, 5, 6, 7] {
            let request = request(17, mode, 0);
            let ticket = TimingTicket::new(scope, 2, 1)
                .with_tracking(0)
                .with_shape((1, [17, 1, 1]), (0, [1, 1, 1]));
            for mutant in [
                TimingMutant::None,
                TimingMutant::SkipWork,
                TimingMutant::OmitFence,
            ] {
                let request = request.clone().with_timing(ticket.with_mutant(mutant));
                let crate::worker::WorkerOutcome::Timed { facts, .. } =
                    super::super::super::execute(&registry, &request).unwrap()
                else {
                    panic!("leaf timing")
                };
                assert_eq!(
                    facts.fence_observed() && !facts.work_skipped(),
                    mutant == TimingMutant::None
                );
                let verdict = crate::benchmark::judge(crate::benchmark::Gate {
                    skipped: facts.work_skipped(),
                    fence_omitted: !facts.fence_observed(),
                    ..crate::benchmark::Gate::clear()
                });
                assert_eq!(verdict.speed_eligible, mutant == TimingMutant::None);
                assert_eq!(verdict.oracle_eligible, mutant == TimingMutant::None);
            }
        }
    }
}
