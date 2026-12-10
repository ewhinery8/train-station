use crate::worker::{
    CaseRequest, RunKind, TimingPattern, TimingScope, TimingTicket, WorkerOutcome,
};

#[test]
fn native_proof_completes_scope_and_owner_lifecycles_without_a_timing_outcome() {
    for (scope, pattern, owners) in [
        (TimingScope::ForwardWarm, TimingPattern::Repeated, 1),
        (TimingScope::ForwardBackward, TimingPattern::Repeated, 1),
        (TimingScope::BackwardOnly, TimingPattern::Repeated, 1),
        (TimingScope::RetainedBackward, TimingPattern::Repeated, 1),
        (TimingScope::ForwardCold, TimingPattern::Repeated, 1),
        (TimingScope::ForwardWarm, TimingPattern::AlternatingShape, 1),
        (TimingScope::ForwardWarm, TimingPattern::Repeated, 2),
    ] {
        let ticket = TimingTicket::new(scope, 2, 1)
            .with_warmup(1)
            .with_owners(owners)
            .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]))
            .with_pattern(pattern)
            .with_tracking(
                if matches!(
                    scope,
                    TimingScope::ForwardBackward
                        | TimingScope::BackwardOnly
                        | TimingScope::RetainedBackward
                ) {
                    3
                } else {
                    0
                },
            );

        let request = CaseRequest::new("native-proof", ("mul", "1.0.0"), (vec![], vec![]))
            .with_run_kind(RunKind::DispatchProof)
            .with_timing(ticket);

        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = super::super::run_timed(&request).unwrap()
        else {
            panic!("native proof returned a timing sample");
        };

        facts.verify(ticket).unwrap();
        assert!(
            publications.is_empty(),
            "native timed ABI exposes metadata only"
        );
        assert!(facts.output_bytes() > 0);
    }
}

#[test]
fn disabled_native_completed_loop_still_drops_every_final_handle() {
    use std::cell::Cell;
    struct Output<'a>(&'a Cell<usize>);
    impl Drop for Output<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    let retired = Cell::new(0);
    let calls = Cell::new(0);

    super::super::completed::measure_with_clock(
        || {
            assert_eq!(retired.get(), calls.get());
            calls.set(calls.get() + 1);
            Ok(Output(&retired))
        },
        (2, 3),
        super::super::Clock::Disabled,
    )
    .unwrap();

    assert_eq!((calls.get(), retired.get()), (5, 5));
}

#[test]
fn native_worker_proof_refuses_to_certify_process_launch_and_exit() {
    let ticket = TimingTicket::new(TimingScope::ProcessCold, 2, 1).with_warmup(1);
    let request = CaseRequest::new("native-process-proof", ("mul", "1.0.0"), (vec![], vec![]))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);

    let error = super::super::run_timed(&request).unwrap_err();
    assert!(error.message().contains("fresh process and exit receipt"));
}
