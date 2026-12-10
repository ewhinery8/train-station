//! Mixed completed-call admission and real candidate gradient-owner sensitivity.

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::worker::{TimingMutant, TimingPattern, TimingScope, TimingTicket};

#[test]
fn mixed_div_floor_manifest_admission_and_candidate_completion() {
    let registry = CandidateRegistry::seed().unwrap();
    let requests = crate::benchmark::mixed_div_floor_backward_requests(2, 1);
    let forwards: std::collections::BTreeMap<_, _> =
        crate::benchmark::div_floor_integer_literal_requests(2, 1)
            .into_iter()
            .map(|row| (row.case_id().to_owned(), row))
            .collect();
    assert_eq!(requests.len(), 56);
    let mut names = std::collections::BTreeSet::new();
    for request in requests {
        assert!(names.insert(request.case_id().to_owned()));
        let ticket = request.timing().unwrap();
        let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
        assert!(super::super::equality::completes_mixed_floor(
            &request, &literal
        ));
        assert_eq!(ticket.scope(), TimingScope::ForwardBackward);
        assert!([1, 2].contains(&ticket.tracking()));
        assert!([1, 4].contains(&ticket.workers()));
        for (slot, base) in literal.bases().iter().enumerate() {
            assert_eq!(ticket.tracks(slot), matches!(base.dtype(), "f32" | "f64"));
        }
        let crate::worker::WorkerOutcome::Timed { facts, .. } =
            super::super::execute(&registry, &request).unwrap()
        else {
            panic!("completed mixed row")
        };
        let crate::correctness::floor_division_int::Outcome::Value { bytes, .. } =
            crate::correctness::floor_division_int::literal_expected(&literal)
        else {
            unreachable!()
        };
        let gradients: usize = literal
            .tensors()
            .iter()
            .zip(literal.bases())
            .enumerate()
            .filter(|(slot, _)| ticket.tracks(*slot))
            .map(|(_, (tensor, base))| {
                tensor.shape().iter().product::<usize>()
                    * crate::fixture::FixtureDtype::named(base.dtype())
                        .unwrap()
                        .width
            })
            .sum();
        assert_eq!(facts.output_bytes(), (bytes.len() + gradients) as u64);
        assert!(facts.fence_observed());
        // Every backward fixture is byte-identical to one frozen forward fixture.
        let forward = &forwards[&request.case_id().replacen("-fb-", "-fw-", 1)];
        assert_eq!(request.fixture(), forward.fixture());
    }
}

#[test]
fn mixed_div_floor_refuses_integer_tracking_views_malformed_and_unsupported_clocks() {
    let registry = CandidateRegistry::seed().unwrap();
    let request = crate::benchmark::mixed_div_floor_backward_requests(1, 0).remove(0);
    let original = request.timing().unwrap();
    let mut tickets = vec![
        original.with_tracking(3),
        original.with_tracking(0),
        original.with_tracking(3 ^ original.tracking()),
        original.with_shape((1, [7, 1, 1]), (1, [9, 1, 1])),
        original.with_owners(2),
        original.with_pattern(TimingPattern::AlternatingShape),
        original.with_pattern(TimingPattern::AlternatingEqualShape),
    ];
    for scope in [
        TimingScope::ForwardCold,
        TimingScope::ProcessCold,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        tickets.push(
            TimingTicket::new(scope, 1, 1)
                .with_tracking(original.tracking())
                .with_shape(
                    (original.rank_a(), original.dims_a()),
                    (original.rank_b(), original.dims_b()),
                ),
        );
    }
    let mut wrong: Vec<_> = tickets
        .into_iter()
        .map(|ticket| request.clone().with_timing(ticket))
        .collect();
    for view in crate::benchmark::div_floor_integer_literal_requests(1, 0)
        .into_iter()
        .filter(|row| {
            row.case_id().contains("i32-f32")
                && (row.case_id().contains("offset33") || row.case_id().contains("transpose3x11"))
        })
    {
        let ticket = view.timing().unwrap();
        wrong.push(
            view.with_timing(
                TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
                    .with_tracking(2)
                    .with_shape(
                        (ticket.rank_a(), ticket.dims_a()),
                        (ticket.rank_b(), ticket.dims_b()),
                    ),
            ),
        );
    }
    wrong.push(
        crate::worker::CaseRequest::new("bad", ("div_floor", "1.0.0"), (vec![], vec![255]))
            .with_timing(original),
    );
    for request in wrong {
        assert!(literal_binary_fixture(&request, request.timing().unwrap()).is_err());
        assert!(super::super::execute(&registry, &request).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&request).is_err());
    }
}

#[test]
fn mixed_div_floor_candidate_completion_retires_real_backing_and_detects_retained_owners() {
    let registry = CandidateRegistry::seed().unwrap();
    for workers in [1, 4] {
        let runtime = super::super::runtime_for(workers).unwrap();
        runtime.enter(|| {
            let request = crate::benchmark::div_floor_literal_requests(1, 0)
                .into_iter()
                .find(|request| {
                    let ticket = request.timing().unwrap();
                    ticket.scope() == TimingScope::ForwardBackward && ticket.workers() == workers
                })
                .unwrap();
            let ticket = request.timing().unwrap().with_tracking(1).with_warmup(0);
            let request = request.with_timing(ticket);
            let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
            let call = Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &[],
                literal: Some(&literal),
            };
            let mut hold = super::super::setup_hold(call, ticket).unwrap();
            let baseline = runtime.memory_stats().requested_live_bytes();
            for retained in [false, true] {
                let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                let gradient = hold.prepared[0].grad().unwrap();
                assert_eq!(gradient.shape(), hold.prepared[0].shape());
                assert_eq!(gradient.dtype(), hold.prepared[0].dtype());
                assert!(
                    crate::worker::process::encode_tensor_bytes(&gradient)
                        .unwrap()
                        .iter()
                        .all(|byte| *byte == 0)
                );
                let alias = retained.then(|| gradient.clone());
                drop(gradient);
                assert!(runtime.memory_stats().requested_live_bytes() > baseline);
                super::super::finish_with_leaves(
                    TimingMutant::None,
                    (&hold.prepared, 1),
                    iteration,
                )
                .unwrap();
                assert!(hold.prepared.iter().all(|leaf| leaf.grad().is_none()));
                assert_eq!(
                    runtime.memory_stats().requested_live_bytes() > baseline,
                    retained
                );
                drop(alias);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
            }
            // The actual legacy finish retains backing through the prepared leaf slot.
            let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
            super::super::finish(TimingMutant::None, iteration).unwrap();
            assert!(hold.prepared[0].grad().is_some());
            assert!(runtime.memory_stats().requested_live_bytes() > baseline);
            hold.prepared[0].zero_grad().unwrap();
            assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
            for fault in 0..3 {
                let mut iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                match fault {
                    0 => {
                        hold.prepared[0].zero_grad().unwrap();
                    }
                    1 => {
                        iteration.tensors.pop();
                    }
                    _ => {
                        iteration.tensors.clear();
                    }
                }
                assert!(
                    super::super::finish_with_leaves(
                        TimingMutant::None,
                        (&hold.prepared, 1),
                        iteration
                    )
                    .is_err()
                );
                hold.prepared[0].zero_grad().unwrap();
            }
            for mutant in [TimingMutant::SkipWork, TimingMutant::OmitFence] {
                let iteration =
                    super::super::work(call, ticket.with_mutant(mutant), (&mut hold, None))
                        .unwrap();
                let outcome =
                    super::super::finish_with_leaves(mutant, (&hold.prepared, 1), iteration);
                if let Ok(receipt) = outcome {
                    let mut observed = super::super::BlockReceipt::new();
                    observed.include(
                        receipt,
                        super::super::RequiredWork::for_scope(ticket.scope()),
                    );
                    assert_ne!(observed.flags(), crate::worker::timed_paths::FLAG_FENCE);
                }
            }
            drop(hold);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        });
    }
}

/// Completed calls release imported inputs, outputs and leaf-gradient backing within their runtime.
#[test]
#[allow(clippy::print_stdout)]
fn mixed_div_floor_completion_releases_backing_and_recovers_at_each_budget() {
    let registry = CandidateRegistry::seed().unwrap();
    for workers in [1, 4] {
        let runtime = super::super::runtime_for(workers).unwrap();
        let mut rows = 0;
        let mut maximum = 0;
        let mut retained = 0;
        runtime.enter(|| {
            for request in crate::benchmark::div_floor_integer_literal_requests(1, 0)
                .into_iter()
                .chain(crate::benchmark::mixed_div_floor_backward_requests(1, 0))
                .filter(|request| request.timing().unwrap().workers() == workers)
            {
                let ticket = request.timing().unwrap();
                let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
                let call = Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&literal),
                };
                let mut hold = super::super::setup_hold(call, ticket).unwrap();
                let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                if ticket.scope() == TimingScope::ForwardBackward {
                    super::super::finish_with_leaves(
                        TimingMutant::None,
                        (&hold.prepared, ticket.tracking()),
                        iteration,
                    )
                    .unwrap();
                } else {
                    super::super::finish(TimingMutant::None, iteration).unwrap();
                }
                drop(hold);
                let stats = runtime.memory_stats();
                assert_eq!(stats.requested_live_bytes(), 0, "{}", request.case_id());
                assert_eq!(stats.backing_charge(), stats.installed_backing());
                maximum = maximum.max(stats.backing_charge());
                retained = retained.max(stats.cached_charge());
                assert!(
                    maximum < 64 * 1024 * 1024,
                    "bounded completed-call retention"
                );
                rows += 1;
            }
            let request = crate::benchmark::div_floor_literal_requests(1, 0)
                .into_iter()
                .find(|request| {
                    let ticket = request.timing().unwrap();
                    ticket.scope() == TimingScope::ForwardWarm && ticket.workers() == workers
                })
                .unwrap();
            let ticket = request.timing().unwrap();
            let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
            let call = Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &[],
                literal: Some(&literal),
            };
            let mut hold = super::super::setup_hold(call, ticket).unwrap();
            let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
            super::super::finish(TimingMutant::None, iteration).unwrap();
            drop(hold);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        });
        assert_eq!(rows, 204);
        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        println!(
            "integer_div_floor_completed_backing\tbudget={workers}\trows={rows}\tmaximum={maximum}\tretained={retained}\tlive=0\treserved=0\ttrim=0"
        );
    }
}
