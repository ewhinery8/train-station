use super::super::{
    BlockReceipt, Call, Iteration, IterationReceipt, Operand, RequiredWork, complete, finish,
    invoke, operands_from, runtime_for, setup_hold, work,
};
use crate::worker::timed_paths::{FLAG_FENCE, FLAG_SKIP};
use crate::worker::{CandidateRegistry, CaseRequest, TimingMutant, TimingScope, TimingTicket};

#[test]
fn receipt_missing_eval_does_not_certify_a_deferred_failure() {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = runtime_for(1).unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1);
    let request = CaseRequest::new(
        "no-eval",
        ("div_trunc_int", "1.0.0"),
        (Vec::new(), Vec::new()),
    )
    .with_timing(ticket);
    let operands = [
        Operand {
            integer: true,
            ..operand(1.0)
        },
        Operand {
            integer: true,
            ..operand(0.0)
        },
    ];
    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };
        let prepared = super::super::materialize(&operands).unwrap();
        let (outputs, _, mut receipt) = invoke(call, &prepared).unwrap();
        // Deliberately skip eval: address observation alone neither executes nor
        // reveals the deferred divisor failure, and cannot certify this receipt.
        let (_, incomplete) =
            super::super::pipeline::complete_with(&outputs, |_| Ok(IterationReceipt::default()))
                .unwrap();
        receipt.merge(incomplete);
        let mut observed = BlockReceipt::new();
        observed.include(receipt, RequiredWork::for_scope(ticket.scope()));
        assert_eq!(observed.flags(), FLAG_SKIP);
        assert!(complete(&outputs).is_err());
    });
}

#[test]
fn receipt_forward_and_fence_cannot_hide_missing_backward() {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = runtime_for(1).unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
        .with_shape((1, [3, 1, 1]), (1, [3, 1, 1]));
    let request = CaseRequest::new("no-backward", ("mul", "1.0.0"), (Vec::new(), Vec::new()))
        .with_timing(ticket);
    let operands = operands_from(&registry, &request, ticket).unwrap();
    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };
        let mut hold = setup_hold(call, ticket).unwrap();
        let (outputs, _, forward) = invoke(call, &hold.prepared).unwrap();
        let incomplete = finish(
            TimingMutant::None,
            Iteration {
                tensors: outputs,
                receipt: forward,
            },
        )
        .unwrap();
        assert!(hold.prepared.iter().all(|leaf| leaf.grad().is_none()));
        let mut observed = BlockReceipt::new();
        observed.include(incomplete, RequiredWork::for_scope(ticket.scope()));
        assert_eq!(observed.flags(), FLAG_FENCE | FLAG_SKIP);
        let real = work(call, ticket, (&mut hold, None)).unwrap();
        let complete = finish(TimingMutant::None, real).unwrap();
        assert!(hold.prepared.iter().all(|leaf| leaf.grad().is_some()));
        observed.include(complete, RequiredWork::for_scope(ticket.scope()));
        assert_eq!(
            observed.flags(),
            FLAG_FENCE | FLAG_SKIP,
            "later real work cannot erase a timed fault"
        );
        let mut fresh = BlockReceipt::new();
        fresh.include(complete, RequiredWork::for_scope(ticket.scope()));
        assert_eq!(fresh.flags(), FLAG_FENCE);
    });
}

#[test]
fn receipt_faults_survive_a_later_real_capture_iteration() {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = runtime_for(1).unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_shape((1, [8, 1, 1]), (1, [8, 1, 1]));
    let request =
        CaseRequest::new("receipt", ("add", "1.0.0"), (Vec::new(), Vec::new())).with_timing(ticket);
    let operands = operands_from(&registry, &request, ticket).unwrap();
    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &operands,
            literal: None,
        };
        let mut hold = setup_hold(call, ticket).unwrap();
        let mut observed = BlockReceipt::new();
        let missing = work(
            call,
            ticket.with_mutant(TimingMutant::SkipWork),
            (&mut hold, None),
        )
        .unwrap();
        observed.include(
            finish(TimingMutant::None, missing).unwrap(),
            RequiredWork::for_scope(ticket.scope()),
        );
        let expected = observed.flags();
        assert_eq!(expected, FLAG_FENCE | FLAG_SKIP);
        runtime.with_dispatch_trace(64, || {
            let real = work(call, ticket, (&mut hold, None)).unwrap();
            finish(TimingMutant::None, real).unwrap();
        });
        assert!(!runtime.selected_paths().is_empty());
        assert_eq!(
            observed.flags(),
            expected,
            "capture is never aggregated into timed receipts"
        );
    });
}

fn operand(value: f32) -> Operand {
    Operand {
        wide: false,
        half: None,
        complex: None,
        integer: false,
        values: vec![value],
        shape: vec![1],
        boolean: false,
        transposed: false,
        channels_last: false,
        index: false,
    }
}
