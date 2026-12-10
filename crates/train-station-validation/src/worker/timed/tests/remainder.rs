//! Exact intake, per-row literal identity, refusals and the matched native clocks of the detached
//! floor `remainder` literal rows. The candidate times them through the core `remainder`
//! operation; the native side times the completed forward and finite backward work.
//! `fmod` literal rows are the unchanged controls.

use super::super::{CandidateRegistry, literal_binary_fixture};
use crate::worker::timed::tests::fmod::typed;
use crate::worker::timed::tests::test_support::{comparison_request, contiguous, ticket};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingPattern, TimingScope, TimingTicket,
};
use crate::{Fixture, StorageBase};

pub(in super::super) fn request(fixture: &Fixture) -> CaseRequest {
    comparison_request("remainder", fixture)
}

/// Dividends `7.5` and `9.5` over the single divisor `2`: the floor quotients are `3` and `4`, so
/// the dividend gradient is the ones seed and the divisor gradient sums `-3 - 4`.
pub(in super::super) fn fixture(dtype: &str, width: usize) -> Fixture {
    typed((dtype, width), &[7.5, 9.5], 2.0)
}

pub(in super::super) fn backward(
    request: &CaseRequest,
    scope: TimingScope,
    tracking: u8,
) -> CaseRequest {
    let ticket = request.timing().unwrap();
    let timing = TimingTicket::new(scope, ticket.iterations(), ticket.workers())
        .with_tracking(tracking)
        .with_shape(
            (ticket.rank_a(), ticket.dims_a()),
            (ticket.rank_b(), ticket.dims_b()),
        );

    request.clone().with_timing(timing)
}

pub(in super::super) fn tracked(request: &CaseRequest, tracking: u8) -> CaseRequest {
    backward(request, TimingScope::ForwardBackward, tracking)
}

#[test]
fn a_remainder_row_with_a_fixture_is_a_literal_row_and_one_without_is_not() {
    assert!(!crate::worker::is_exact_literal_binary("remainder"));
    assert!(crate::worker::is_literal_binary_row("remainder", true));
    assert!(!crate::worker::is_literal_binary_row("remainder", false));
    for operation in ["remainder_int", "remainder_f64", "floor_quotient", "rem"] {
        assert!(!crate::worker::is_literal_binary_row(operation, true));
        assert!(!crate::worker::is_literal_binary_row(operation, false));
    }

    // The truncating control keeps its identity beside the new name.
    assert!(crate::worker::is_literal_binary_row("fmod", true));
    assert!(!crate::worker::is_literal_binary_row("fmod", false));
}

#[test]
fn remainder_literals_reach_the_clock_with_their_typed_bytes() {
    for (dtype, width) in [("f32", 4), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        let operands = fixture(dtype, width);
        let forward = request(&operands);

        for request in [
            forward.clone(),
            tracked(&forward, 1),
            tracked(&forward, 2),
            tracked(&forward, 3),
        ] {
            let ticket = request.timing().unwrap();
            let literal = literal_binary_fixture(&request, ticket)
                .unwrap()
                .unwrap_or_else(|| panic!("{dtype} {} literal", ticket.tracking()));
            assert_eq!(literal.encode().unwrap(), operands.encode().unwrap());
        }

        let (snapshot, seed) = super::super::fixture_snapshot(&forward, false).unwrap();
        assert!(seed.is_none(), "{dtype}");
        assert_eq!(snapshot.encode().unwrap(), forward.fixture(), "{dtype}");
        assert!(
            super::super::fixture_snapshot(&forward, true).is_err(),
            "{dtype}"
        );
    }
}

/// The intake accepts the row and the candidate registry times it: the registry gained
/// `remainder` with the core capability, which replaced the earlier refusal pin.
#[test]
fn the_candidate_times_the_remainder_rows_now_that_the_core_has_the_operation() {
    let registry = CandidateRegistry::seed().unwrap();
    for (dtype, width) in [("f32", 4), ("f64", 8)] {
        let forward = request(&fixture(dtype, width));
        for request in [forward.clone(), tracked(&forward, 3)] {
            let ticket = request.timing().unwrap();
            assert!(
                literal_binary_fixture(&request, ticket).unwrap().is_some(),
                "{dtype}"
            );
            assert!(
                super::super::execute(&registry, &request).is_ok(),
                "{dtype}"
            );
        }
    }
}

#[test]
fn generated_remainder_requests_decline_the_literal_path() {
    // No fixture: the intake declines whatever the scope, tracking or pattern.

    for scope in [
        TimingScope::ForwardWarm,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        for tracking in [0, 1, 3] {
            let request = CaseRequest::new("generated", ("remainder", "1.0.0"), (vec![], vec![]))
                .with_timing(
                    TimingTicket::new(scope, 2, 1)
                        .with_tracking(tracking)
                        .with_pattern(TimingPattern::FmodVaried)
                        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1])),
                );
            assert!(
                literal_binary_fixture(&request, request.timing().unwrap())
                    .unwrap()
                    .is_none(),
                "{scope:?} {tracking}"
            );

            // Without a literal the registry takes the generic path, as it does for `fmod`.
            let control = CaseRequest::new("generated", ("fmod", "1.0.0"), (vec![], vec![]))
                .with_timing(request.timing().unwrap());
            let registry = CandidateRegistry::seed().unwrap();
            assert_eq!(
                super::super::execute(&registry, &request).is_ok(),
                super::super::execute(&registry, &control).is_ok(),
                "{scope:?} {tracking}"
            );
        }
    }

    // A fixture on another operation never becomes a remainder literal.
    let operands = fixture("f32", 4);
    for operation in ["remainder_int", "add_f64", "mul_int"] {
        let request = comparison_request(operation, &operands);
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap())
                .unwrap()
                .is_none(),
            "{operation}"
        );
    }
}

#[test]
fn remainder_literal_rejects_malformed_and_unsupported_clock_requests() {
    let operands = fixture("f32", 4);
    let forward = request(&operands);
    let valid = tracked(&forward, 3);
    let valid_ticket = valid.timing().unwrap();
    let forward_ticket = forward.timing().unwrap();

    let mut bad = vec![
        forward.clone().with_run_kind(RunKind::Vjp),
        forward
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        forward
            .clone()
            .with_force_path("remainder_cpu_scalar", "1.0.0"),
        forward.clone().with_timing(forward_ticket.with_tracking(1)),
        forward.clone().with_timing(forward_ticket.with_owners(2)),
        forward
            .clone()
            .with_timing(forward_ticket.with_pattern(TimingPattern::Transposed)),
        forward
            .clone()
            .with_timing(forward_ticket.with_shape((1, [3, 1, 1]), (1, [1, 1, 1]))),
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        valid
            .clone()
            .with_force_path("remainder_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(valid_ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(valid_ticket.with_shape((1, [3, 1, 1]), (1, [1, 1, 1]))),
        tracked(&forward, 0),
        tracked(&forward, 4),
        tracked(&forward, 7),
        CaseRequest::new(
            "version",
            ("remainder", "2.0.0"),
            (vec![], operands.encode().unwrap()),
        )
        .with_timing(valid_ticket),
        CaseRequest::new(
            "attrs",
            ("remainder", "1.0.0"),
            (vec![1], operands.encode().unwrap()),
        )
        .with_timing(valid_ticket),
    ];

    for pattern in [
        TimingPattern::Transposed,
        TimingPattern::PowVaried,
        TimingPattern::FmodVaried,
    ] {
        bad.push(
            valid
                .clone()
                .with_timing(valid_ticket.with_pattern(pattern)),
        );
    }

    // The backward-only, retained and cold clocks have no literal form, tracked or not.
    for scope in [
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        for tracking in [0u8, 1, 3] {
            bad.push(backward(&forward, scope, tracking));
        }
    }

    for count in [1, 3] {
        let bases = (0..count)
            .map(|index| StorageBase::typed(format!("b{index}"), "f32", (vec![1], vec![0; 4])))
            .collect();
        let tensors = (0..count)
            .map(|index| contiguous(format!("t{index}"), format!("b{index}"), (&[1], 4)))
            .collect();
        bad.push(
            CaseRequest::new(
                "bad-count",
                ("remainder", "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_timing(ticket(&operands)),
        );
    }

    let registry = CandidateRegistry::seed().unwrap();
    for request in bad {
        let ticket = request.timing().unwrap();
        assert!(
            literal_binary_fixture(&request, ticket).is_err(),
            "{} {:?} {}",
            request.case_id(),
            ticket.scope(),
            ticket.tracking()
        );
        assert!(super::super::execute(&registry, &request).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&request).is_err());
    }
}

/// An integer or Bool operand has no gradient, so tracking it is refused before the clock, while
/// its forward row reaches the intake. A view keeps its forward clock but not the backward one.
#[test]
fn remainder_backward_refuses_integer_tracking_and_view_operands() {
    let integer = Fixture::new(
        vec![
            StorageBase::typed("left", "i32", (vec![2], vec![7, 0, 0, 0, 9, 0, 0, 0])),
            StorageBase::typed("right", "i32", (vec![1], vec![2, 0, 0, 0])),
        ],
        vec![
            contiguous("left", "left", (&[2], 4)),
            contiguous("right", "right", (&[1], 4)),
        ],
    );

    let forward = request(&integer);

    assert!(
        literal_binary_fixture(&forward, forward.timing().unwrap())
            .unwrap()
            .is_some()
    );

    for tracking in 1..=3 {
        let request = tracked(&forward, tracking);
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap()).is_err(),
            "integer {tracking}"
        );
    }

    let view = request(&crate::worker::timed::tests::fmod_backward::transposed_fixture());
    assert!(
        literal_binary_fixture(&view, view.timing().unwrap())
            .unwrap()
            .is_some()
    );
    for tracking in 1..=3 {
        let request = tracked(&view, tracking);
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap()).is_err(),
            "view {tracking}"
        );
    }
}

#[cfg(feature = "libtorch-reference")]
mod native {
    use super::{backward, fixture, request, tracked};
    use crate::worker::{TimingMutant, TimingScope, TimingTicket, WorkerOutcome};

    /// The native clock retires the same completed forward work as the candidate will: the output
    /// in the operand dtype, for every width and worker count.
    #[test]
    fn native_remainder_forward_retires_the_output_inside_the_clock() {
        for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
            for workers in [1, 4] {
                let timing = TimingTicket::new(TimingScope::ForwardWarm, 3, workers)
                    .with_warmup(1)
                    .with_tracking(0)
                    .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]));
                let request = request(&fixture(dtype, width as usize)).with_timing(timing);

                let WorkerOutcome::Timed { facts, .. } =
                    crate::worker::probe_native_timed(&request).unwrap()
                else {
                    panic!("native forward {dtype}");
                };

                let label = format!("{dtype} {workers}");
                assert_eq!(facts.output_bytes(), 2 * width, "{label}");
                assert!(facts.fence_observed(), "{label}");

                let faulty = request.with_timing(timing.with_mutant(TimingMutant::SkipWork));
                assert!(
                    crate::worker::probe_native_timed(&faulty).is_err(),
                    "{label}"
                );
            }
        }
    }

    /// The finite backward clock drops the output and every gradient inside the clock: the output
    /// plus the requested gradients in the operand dtype.
    #[test]
    fn native_remainder_backward_retires_output_and_gradients_inside_the_clock() {
        for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
            for (tracking, elements) in [(1u8, 4u64), (2, 3), (3, 5)] {
                for workers in [1, 4] {
                    let base = request(&fixture(dtype, width as usize));
                    let timing = TimingTicket::new(TimingScope::ForwardBackward, 3, workers)
                        .with_warmup(1)
                        .with_tracking(tracking)
                        .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]));
                    let request = base.with_timing(timing);

                    let WorkerOutcome::Timed { facts, .. } =
                        crate::worker::probe_native_timed(&request).unwrap()
                    else {
                        panic!("native backward {dtype}");
                    };

                    let label = format!("{dtype} {tracking} {workers}");
                    assert_eq!(facts.output_bytes(), elements * width, "{label}");
                    assert!(facts.fence_observed(), "{label}");

                    let faulty = request.with_timing(timing.with_mutant(TimingMutant::SkipWork));
                    assert!(
                        crate::worker::probe_native_timed(&faulty).is_err(),
                        "{label}"
                    );
                }
            }
        }
    }

    /// The scopes without a literal form stay refused natively, as does an untracked backward.
    #[test]
    fn native_remainder_refuses_clocks_without_a_literal_form() {
        let base = request(&fixture("f32", 4));

        for scope in [
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            assert!(
                crate::worker::probe_native_timed(&backward(&base, scope, 3)).is_err(),
                "{scope:?}"
            );
        }

        assert!(crate::worker::probe_native_timed(&tracked(&base, 0)).is_err());
    }
}

/// Every frozen `remainder` row, forward and finite backward, retires its live bytes and holds no
/// reservation after the hold drops, under the one- and four-worker budgets.
#[test]
#[allow(clippy::print_stdout)]
fn remainder_rows_retain_no_live_or_reserved_backing_at_one_and_four_workers() {
    let registry = CandidateRegistry::seed().unwrap();
    for workers in [1, 4] {
        let runtime = super::super::runtime_for(workers).unwrap();
        let (mut maximum, mut rows) = (0, 0);

        runtime.enter(|| {
            for request in crate::benchmark::remainder_literal_requests(2, 1) {
                let ticket = request.timing().unwrap();
                let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();
                let call = super::super::Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&literal),
                };

                let mut hold = super::super::setup_hold(call, ticket).unwrap();
                let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                super::super::finish(crate::worker::TimingMutant::None, iteration).unwrap();
                drop(hold);

                let stats = runtime.memory_stats();
                assert_eq!(stats.requested_live_bytes(), 0, "{}", request.case_id());
                assert_eq!(stats.backing_charge(), stats.installed_backing());
                maximum = maximum.max(stats.backing_charge());
                assert!(maximum < 64 * 1024 * 1024, "bounded backing");
                rows += 1;
            }
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(rows, 84);
        println!(
            "remainder_backing\tbudget={workers}\trows={rows}\tmax={maximum}\tlive=0\treserved=0\ttrim=0"
        );
    }
}
