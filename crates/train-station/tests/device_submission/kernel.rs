use std::sync::Arc;

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{
    EventId, ProviderIdentity, StreamId, Submission, SubmissionResources,
};
use train_station::tensor::Layout;
use train_station::{RuntimeBuilder, Tensor, TensorError};

use super::support::{FOREIGN, Finished, State};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Pair;

impl Operation for Pair {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = (Tensor, Tensor);
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::two(
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
            TensorSpec::new(input.dtype, input.layout.clone(), input.device),
        ))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

struct RawCall {
    source: *const u8,
    outputs: [*mut u8; 2],
    bytes: usize,
}
// SAFETY: core retains and joins all inputs/outputs through the returned submission.
unsafe impl Send for RawCall {}
impl RawCall {
    fn run(self, state: Arc<State>) {
        for (ordinal, pointer) in self.outputs.into_iter().enumerate() {
            if ordinal == 1 && state.fail.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            // SAFETY: fresh nonoverlapping outputs and initialized input span;
            // the core's completion-owning wrapper retains both through retirement.
            unsafe {
                std::ptr::copy_nonoverlapping(self.source, pointer, self.bytes);
            }
        }

        state.output_ready.open();
        state.release_reader.wait();

        // SAFETY: deliberately read after output readiness; core still owns the input.
        std::hint::black_box(unsafe { self.source.read() });
        state.retired.open();
    }
}

struct AsyncPair(Arc<State>);
// SAFETY: only admits a contiguous foreign fake F32 input; async writes are
// exclusive, never published before the final-reader event, with terminal failure.
unsafe impl Kernel for AsyncPair {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.inputs[0].dtype == train_station::F32_DTYPE.identity()
            && signature.inputs[0].device == FOREIGN
            && signature.inputs[0].layout.is_contiguous()
            && signature.inputs[0].layout.numel() > 0
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let offset = call.inputs()[0].spec().layout.byte_offset();
        let source = call.inputs()[0].as_ptr().wrapping_add(offset);
        let bytes = call.inputs()[0].spec().layout.numel() * 4;
        let device = call.device().expect("foreign bound device");
        assert_eq!(device.identity(), FOREIGN);

        let raw = RawCall {
            source,
            outputs: [
                call.outputs()[0].as_mut_ptr().wrapping_add(offset),
                call.outputs()[1].as_mut_ptr().wrapping_add(offset),
            ],
            bytes,
        };

        let state = std::sync::Arc::clone(&self.0);
        std::thread::spawn(move || raw.run(state));

        // SAFETY: returned final-reader completion encloses both writes and all
        // remaining reads, even when the provider reports partial launch failure.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(device, 0), 10),
                Finished(std::sync::Arc::clone(&self.0)),
                SubmissionResources::new(),
            )
        }))
    }
}

pub fn install(builder: &mut RuntimeBuilder, state: Arc<State>) {
    let identity = OperationIdentity {
        name: "controlled-pair",
        version: "1.0.0",
    };

    builder
        .register_operation::<Pair>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            input_arity: Arity::Exact(1),
            failure: FailureBehavior::ContentTotal,
            aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
            effects: EffectSet::PURE,
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "controlled-pair",
                    version: "1.0.0",
                },
                priority: 0,
                provider: ProviderIdentity::of::<AsyncPair>("1.0.0"),
            },
            AsyncPair(state),
        )
        .unwrap();
}
