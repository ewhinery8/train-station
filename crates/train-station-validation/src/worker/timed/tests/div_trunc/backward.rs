//! Literal rounded-division backward admission, present-zero publication and completed owners.

#[cfg(feature = "libtorch-reference")]
use crate::worker::WorkerOutcome;
use crate::worker::timed::tests::fmod::typed;
use crate::worker::timed::tests::test_support::comparison_request;
use crate::worker::timed::{Call, CandidateRegistry, literal_binary_fixture};
use crate::worker::{CaseRequest, TimingMutant, TimingScope, TimingTicket};

fn request((dtype, width): (&str, usize), tracking: u8, workers: u32) -> CaseRequest {
    let fixture = typed((dtype, width), &[7.5, -9.5], 2.0);
    comparison_request("div_trunc", &fixture).with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 3, workers)
            .with_warmup(1)
            .with_tracking(tracking)
            .with_shape((1, [2, 1, 1]), (1, [1, 1, 1])),
    )
}

fn gradients(leaves: &[train_station::Tensor]) -> Vec<Option<Vec<u8>>> {
    leaves
        .iter()
        .map(|leaf| {
            leaf.grad()
                .map(|gradient| crate::worker::process::encode_tensor_bytes(&gradient).unwrap())
        })
        .collect()
}

#[test]
fn div_trunc_backward_admits_exact_literals_and_publishes_present_zero_gradients() {
    use crate::worker::timed::{execute, finish_call, runtime_for, setup_hold, work};

    let registry = CandidateRegistry::seed().unwrap();

    for (dtype, width) in [("f32", 4), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        for tracking in 1..=3 {
            for workers in [1, 4] {
                let request = request((dtype, width), tracking, workers);
                let ticket = request.timing().unwrap().with_warmup(0);
                let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
                assert_eq!(literal.encode().unwrap(), request.fixture());

                for populated in [false, true] {
                    let runtime = runtime_for(workers).unwrap();
                    runtime.enter(|| {
                        let call = Call {
                            registry: &registry,
                            request: &request,
                            runtime: &runtime,
                            operands: &[],
                            literal: Some(&literal),
                        };

                        let mut hold = setup_hold(call, ticket).unwrap();
                        assert!(hold.retire_leaf_gradients);

                        if populated {
                            for (slot, input) in hold.prepared.iter().enumerate() {
                                if ticket.tracks(slot) {
                                    let seed = train_station::Tensor::from_iter(
                                        std::iter::repeat_n(-2f32, input.numel()),
                                        input.shape(),
                                    )
                                    .unwrap()
                                    .cast(input.dtype())
                                    .unwrap();
                                    input
                                        .backward_with(
                                            train_station::BackwardOptions::new().with_seed(seed),
                                        )
                                        .unwrap();
                                }
                            }
                        }

                        let before = gradients(&hold.prepared);
                        let iteration = work(call, ticket, (&mut hold, None)).unwrap();

                        for (slot, (gradient, existing)) in gradients(&hold.prepared)
                            .into_iter()
                            .zip(before)
                            .enumerate()
                        {
                            if !ticket.tracks(slot) {
                                assert!(gradient.is_none(), "{dtype} {tracking} slot {slot}");
                                continue;
                            }
                            // A positive-zero adjoint leaves a finite existing gradient's bits.
                            let gradient = gradient.unwrap();
                            let expected = existing.unwrap_or_else(|| vec![0; gradient.len()]);
                            assert_eq!(gradient, expected, "{dtype} {tracking} {populated}");
                        }

                        finish_call(ticket, (&hold, iteration)).unwrap();
                        assert!(hold.prepared.iter().all(|leaf| leaf.grad().is_none()));
                    });
                }

                assert!(execute(&registry, &request).is_ok());
                let forward = comparison_request("div_trunc", &literal);
                assert!(execute(&registry, &forward).is_ok());
            }
        }
    }
}

#[test]
fn div_trunc_backward_refuses_invalid_tracking_views_and_missing_literals() {
    let valid = request(("f32", 4), 3, 1);
    let ticket = valid.timing().unwrap();
    let mut bad: Vec<_> = [0, 4, 7]
        .into_iter()
        .map(|tracking| valid.clone().with_timing(ticket.with_tracking(tracking)))
        .collect();
    bad.push(
        CaseRequest::new("missing", ("div_trunc", "1.0.0"), (vec![], vec![])).with_timing(ticket),
    );

    let view = crate::worker::timed::tests::fmod_backward::transposed_fixture();
    bad.push(
        comparison_request("div_trunc", &view).with_timing(
            TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
                .with_tracking(3)
                .with_shape((2, [2, 2, 1]), (2, [2, 2, 1])),
        ),
    );

    let integer = crate::Fixture::new(
        vec![
            crate::StorageBase::typed(
                "left",
                "i32",
                (vec![2], [7i32.to_le_bytes(), 9i32.to_le_bytes()].concat()),
            ),
            crate::StorageBase::typed("right", "i32", (vec![1], 2i32.to_le_bytes().to_vec())),
        ],
        vec![
            crate::worker::timed::tests::test_support::contiguous("left", "left", (&[2], 4)),
            crate::worker::timed::tests::test_support::contiguous("right", "right", (&[1], 4)),
        ],
    );
    bad.push(comparison_request("div_trunc", &integer).with_timing(ticket));

    let registry = CandidateRegistry::seed().unwrap();
    for bad in bad {
        assert!(literal_binary_fixture(&bad, bad.timing().unwrap()).is_err());
        assert!(crate::worker::timed::execute(&registry, &bad).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&bad).is_err());
    }
}

#[test]
fn div_trunc_completed_owner_checks_publication_fences_and_final_disposal() {
    use crate::worker::timed::{finish_call, runtime_for, setup_hold, work};

    let registry = CandidateRegistry::seed().unwrap();

    for workers in [1, 4] {
        for tracking in 1..=3 {
            let runtime = runtime_for(workers).unwrap();
            runtime.enter(|| {
                // The completed owner is exercised on the floor quotient's public gradients.
                let fixture = typed(("f32", 4), &[7.5, -9.5], 2.0);
                let request = comparison_request("div_floor", &fixture).with_timing(
                    request(("f32", 4), tracking, workers)
                        .timing()
                        .unwrap()
                        .with_warmup(0),
                );
                let ticket = request.timing().unwrap();

                let call = Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&fixture),
                };

                let mut hold = setup_hold(call, ticket).unwrap();
                hold.retire_leaf_gradients = true;

                for _ in 0..3 {
                    let iteration = work(call, ticket, (&mut hold, None)).unwrap();
                    let receipt = finish_call(ticket, (&hold, iteration)).unwrap();
                    let mut block = crate::worker::timed::BlockReceipt::new();
                    block.include(
                        receipt,
                        crate::worker::timed::RequiredWork::for_scope(ticket.scope()),
                    );
                    assert_eq!(block.flags(), crate::worker::timed_paths::FLAG_FENCE);
                    assert!(hold.prepared.iter().all(|leaf| leaf.grad().is_none()));
                }

                for fault in 0..3 {
                    let mut iteration = work(call, ticket, (&mut hold, None)).unwrap();
                    match fault {
                        0 => {
                            hold.prepared
                                .iter()
                                .for_each(|leaf| leaf.zero_grad().unwrap());
                        }
                        1 => {
                            iteration.tensors.pop();
                        }
                        _ => {
                            iteration.tensors.clear();
                        }
                    }
                    assert!(finish_call(ticket, (&hold, iteration)).is_err());
                }

                for mutant in [TimingMutant::SkipWork, TimingMutant::OmitFence] {
                    let iteration =
                        work(call, ticket.with_mutant(mutant), (&mut hold, None)).unwrap();
                    if let Ok(receipt) = finish_call(ticket.with_mutant(mutant), (&hold, iteration))
                    {
                        let mut block = crate::worker::timed::BlockReceipt::new();
                        block.include(
                            receipt,
                            crate::worker::timed::RequiredWork::for_scope(ticket.scope()),
                        );
                        assert_ne!(block.flags(), crate::worker::timed_paths::FLAG_FENCE);
                    }
                }

                let iteration = work(call, ticket, (&mut hold, None)).unwrap();
                let alias = iteration.tensors.last().unwrap().clone();
                finish_call(ticket, (&hold, iteration)).unwrap();
                drop(hold);

                assert!(runtime.memory_stats().requested_live_bytes() > 0);
                drop(alias);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            });
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn div_trunc_backward_native_clock_observes_each_actual_slot_and_recovers() {
    for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        for (tracking, elements) in [(1, 4), (2, 3), (3, 5)] {
            for workers in [1, 4] {
                let valid = request((dtype, width as usize), tracking, workers);
                for _ in 0..2 {
                    let WorkerOutcome::Timed { facts, .. } =
                        crate::worker::probe_native_timed(&valid).unwrap()
                    else {
                        panic!("native completed trunc")
                    };
                    assert_eq!(facts.output_bytes(), elements * width);
                    assert!(facts.fence_observed() && !facts.work_skipped());
                    assert!(!facts.reused_ready() && !facts.materialized_inside());
                }
                let faulty = valid
                    .clone()
                    .with_timing(valid.timing().unwrap().with_mutant(TimingMutant::SkipWork));
                assert!(crate::worker::probe_native_timed(&faulty).is_err());
                assert!(crate::worker::probe_native_timed(&valid).is_ok());
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn div_trunc_backward_native_clock_counts_scalar_and_original_divisor_gradients() {
    let rows = crate::correctness::half_quotient::gradient_scenarios();
    let mut names = std::collections::BTreeSet::new();
    let mut checked = 0;
    for row in rows.iter().filter(|row| {
        row.name().ends_with("_rank0")
            || row.name().ends_with("_scalar_divisor_f32")
            || row.name().ends_with("_scalar_divisor_f64")
            || row.name().ends_with("_broadcast_one_by_one")
    }) {
        names.insert(row.name().to_owned());
        for tracking in 1..=3 {
            for workers in [1, 4] {
                let forward = comparison_request("div_trunc", row.fixture());
                let original = forward.timing().unwrap();
                let ticket = TimingTicket::new(TimingScope::ForwardBackward, 2, workers)
                    .with_warmup(1)
                    .with_tracking(tracking)
                    .with_shape(
                        (original.rank_a(), original.dims_a()),
                        (original.rank_b(), original.dims_b()),
                    );
                let request = forward.with_timing(ticket);
                let expected = row.native().unwrap().bytes().len()
                    + row.vjps()[0]
                        .dividend
                        .as_ref()
                        .filter(|_| tracking & 1 != 0)
                        .map_or(0, |gradient| gradient.expected.bytes().len())
                    + row.vjps()[0]
                        .divisor
                        .as_ref()
                        .filter(|_| tracking & 2 != 0)
                        .map_or(0, |gradient| gradient.expected.bytes().len());
                let WorkerOutcome::Timed { facts, .. } =
                    crate::worker::probe_native_timed(&request).unwrap()
                else {
                    panic!("native scalar completed trunc")
                };
                assert_eq!(
                    facts.output_bytes(),
                    expected as u64,
                    "{} mask{tracking}",
                    row.name()
                );
                checked += 1;
            }
        }
    }
    let mut expected = std::collections::BTreeSet::from([
        "div_trunc_f32_rank0".to_owned(),
        "div_trunc_f64_rank0".to_owned(),
    ]);
    for half in ["f16", "bf16"] {
        for suffix in [
            "scalar_divisor_f32",
            "scalar_divisor_f64",
            "broadcast_one_by_one",
            "contrast_0p7_single_rank0",
            "contrast_3_single_rank0",
            "contrast_5p5_single_rank0",
        ] {
            expected.insert(format!("half_quotient_{half}_{suffix}"));
        }
    }
    assert_eq!(names, expected);
    assert_eq!(checked, 84);
}
