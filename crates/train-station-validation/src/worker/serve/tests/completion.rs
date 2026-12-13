use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{
    Completion, CpuExecutionOptions, EventId, ProviderIdentity, StreamId, Submission,
    SubmissionResources,
};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use crate::contract::{AddValidation, ValidationOperation, operation_error};
use crate::worker::{
    CandidateRegistry, CaseRequest, MessageKind, ProtocolLimits, RunKind, TimingScope,
    TimingTicket, WorkerOutcome, decode_frame,
};
use crate::{OperationContract, ValidationError, ValidationErrorKind};

// Serialize the two completion tests' private terminal-observation counters.
static PROBE_IN_USE: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
struct ProbeGuard;

impl ProbeGuard {
    fn acquire() -> Self {
        while PROBE_IN_USE
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
        Self
    }
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        PROBE_IN_USE.store(false, Ordering::Release);
    }
}

static OBSERVATIONS: AtomicUsize = AtomicUsize::new(0);
static FAIL_AT: AtomicUsize = AtomicUsize::new(0);
const DIAGNOSTIC: &str = "controlled terminal completion failure";
const PROBE: OperationIdentity = OperationIdentity {
    name: "completion-probe",
    version: "1.0.0",
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct CompletionProbe;

impl Operation for CompletionProbe {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            input.layout.clone(),
            input.device,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl ValidationOperation for CompletionProbe {
    type Attributes = ();

    fn contract() -> OperationContract {
        // Reuse the worker's ordinary add input recipe; the output is a completion probe.
        AddValidation::contract()
    }

    fn candidate(_: &(), _: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let observations = OBSERVATIONS.load(Ordering::SeqCst);

        let mut builder = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
            .install(BuiltinCpuProvider)
            .map_err(operation_error)?;
        builder
            .register_operation::<Self>(OperationSpec {
                identity: PROBE,
                domain: OperationDomain::ANY,
                input_arity: Arity::Exact(1),
                failure: FailureBehavior::ContentTotal,
                aliases: &[OutputAlias::Fresh],
                effects: EffectSet::PURE,
            })
            .map_err(operation_error)?;
        builder
            .register_kernel(
                KernelSpec {
                    operation: PROBE,
                    identity: KernelIdentity {
                        name: "completion-probe",
                        version: "1.0.0",
                    },
                    priority: 0,
                    provider: ProviderIdentity::of::<Self>("1.0.0"),
                },
                Self,
            )
            .map_err(operation_error)?;

        let runtime = builder.build().map_err(operation_error)?;
        let outputs = runtime.enter(|| {
            let input = Tensor::from_slice(&[0.0f32]).map_err(operation_error)?;
            Ok::<_, ValidationError>(vec![input.apply(Self).map_err(operation_error)?])
        })?;
        drop(runtime);

        assert_eq!(
            OBSERVATIONS.load(Ordering::SeqCst),
            observations,
            "candidate construction must leave terminal observation to the timing fence",
        );

        Ok(outputs)
    }
}

// SAFETY: admits one fresh, contiguous F32 scalar and initializes it before
// returning a submission with no remaining payload accesses.
unsafe impl Kernel for CompletionProbe {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 1
            && signature.outputs[0].dtype == F32_DTYPE.identity()
            && signature.outputs[0].layout.shape() == [1]
            && signature.outputs[0].layout.is_contiguous()
            && signature.outputs[0].layout.byte_offset() == 0
            && signature.outputs[0].device == train_station::runtime::CPU_DEVICE
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let device = call.device().expect("registered CPU context");
        let output = &mut call.outputs()[0];

        // SAFETY: the admitted fresh F32 scalar has one aligned writable element.
        unsafe { output.as_mut_ptr().cast::<f32>().write(0.0) };
        // SAFETY: the output is initialized and no accesses outlive this call.
        // Only the terminal verdict is deferred to the worker's evaluation fence.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(device, 0), 1),
                Terminal(AtomicBool::new(false)),
                SubmissionResources::new(),
            )
        }))
    }
}

#[derive(Debug)]
struct Terminal(AtomicBool);

// SAFETY: neither method accesses payloads; wait returns a terminal verdict
// without unwinding, and is_complete becomes true only after that observation.
unsafe impl Completion for Terminal {
    fn wait(&self) -> Result<(), TensorError> {
        let observation = OBSERVATIONS.fetch_add(1, Ordering::SeqCst) + 1;
        self.0.store(true, Ordering::SeqCst);

        if observation == FAIL_AT.load(Ordering::SeqCst) {
            Err(TensorError::new(ErrorKind::Execution, DIAGNOSTIC))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

#[test]
fn deferred_completion_failure_rejects_the_sample() {
    let _probe = ProbeGuard::acquire();
    let mut registry = CandidateRegistry::new();
    registry.install::<CompletionProbe>().unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_warmup(1)
        .with_tracking(0)
        .with_shape((1, [1, 1, 1]), (1, [1, 1, 1]));
    let request =
        CaseRequest::new("completion", ("add", "1.0.0"), (vec![], vec![])).with_timing(ticket);
    let limits = ProtocolLimits::DEFAULT;

    // One warmup, two timed iterations and one capture must each observe a terminal verdict.
    // Reject separately in warmup, either timed iteration, and the final path capture.
    for fail_at in 0..=4 {
        OBSERVATIONS.store(0, Ordering::SeqCst);
        FAIL_AT.store(fail_at, Ordering::SeqCst);

        let outcome = super::super::dispatch_candidate(&registry, &request, limits);

        assert_eq!(
            OBSERVATIONS.load(Ordering::SeqCst),
            if fail_at == 0 { 4 } else { fail_at },
        );

        let expected_kind = if fail_at == 0 {
            let WorkerOutcome::Timed { facts, .. } = &outcome else {
                panic!("successful completions must produce a timing sample: {outcome:?}");
            };
            assert!(facts.fence_observed() && !facts.work_skipped());
            assert_eq!(facts.output_bytes(), 4);
            MessageKind::Reply
        } else {
            assert_eq!(
                outcome,
                WorkerOutcome::Failure {
                    kind: ValidationErrorKind::Operation,
                    message: DIAGNOSTIC.to_string(),
                    operation_kind: Some(ErrorKind::Execution),
                    mutation_atomic: true,
                },
            );
            MessageKind::Error
        };

        let frame = outcome.encode(request.case_id(), limits).unwrap();
        let (kind, payload) = decode_frame(&frame).unwrap();
        assert_eq!(kind, expected_kind);
        let (case_id, decoded) = WorkerOutcome::decode(payload, limits).unwrap();
        assert_eq!(case_id, request.case_id());
        assert_eq!(decoded, outcome);
    }
}

#[test]
fn deferred_completion_failure_rejects_dispatch_proof_before_completed() {
    let _probe = ProbeGuard::acquire();
    let mut registry = CandidateRegistry::new();
    registry.install::<CompletionProbe>().unwrap();
    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_warmup(1)
        .with_tracking(0)
        .with_shape((1, [1, 1, 1]), (1, [1, 1, 1]));
    let request = CaseRequest::new("completion-proof", ("add", "1.0.0"), (vec![], vec![]))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);
    let limits = ProtocolLimits::DEFAULT;

    assert!(
        crate::worker::timed::clock::Clock::for_request(&request)
            .start()
            .is_none()
    );

    // Exercise a real terminal error in warmup, either proof call, and capture.
    for fail_at in 0..=4 {
        OBSERVATIONS.store(0, Ordering::SeqCst);
        FAIL_AT.store(fail_at, Ordering::SeqCst);

        let outcome = super::super::dispatch_candidate(&registry, &request, limits);

        assert_eq!(
            OBSERVATIONS.load(Ordering::SeqCst),
            if fail_at == 0 { 4 } else { fail_at },
        );

        let expected_kind = if fail_at == 0 {
            let WorkerOutcome::Completed {
                facts,
                publications,
                ..
            } = &outcome
            else {
                panic!("successful proof must complete without timing: {outcome:?}");
            };
            facts.verify(ticket).unwrap();
            assert_eq!(facts.owner_calls(), [2]);
            assert_eq!(facts.output_bytes(), 4);
            assert_eq!(publications.len(), 1);
            assert_eq!(publications[0].bytes(), 0.0f32.to_le_bytes());
            MessageKind::Reply
        } else {
            assert_eq!(
                outcome,
                WorkerOutcome::Failure {
                    kind: ValidationErrorKind::Operation,
                    message: DIAGNOSTIC.to_string(),
                    operation_kind: Some(ErrorKind::Execution),
                    mutation_atomic: true,
                },
            );
            MessageKind::Error
        };

        let frame = outcome.encode(request.case_id(), limits).unwrap();
        let (kind, payload) = decode_frame(&frame).unwrap();
        assert_eq!(kind, expected_kind);
        let (case_id, decoded) = WorkerOutcome::decode(payload, limits).unwrap();
        assert_eq!(case_id, request.case_id());
        assert_eq!(decoded, outcome);
    }
}
