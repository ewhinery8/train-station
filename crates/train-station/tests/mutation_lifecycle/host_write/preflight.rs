//! Count producer calls and backing checkouts at the two host-write boundaries.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity, TuningMode, TuningPolicy};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::{
    ErrorKind, F32_DTYPE, Tensor, TensorError, enable_grad, kind, no_grad, plain, values,
};

const PRODUCER: OperationIdentity = OperationIdentity {
    name: "host_write_probe",
    version: "1.0.0",
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct WriteProbe;

impl Operation for WriteProbe {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

#[derive(Debug)]
struct ProbeKernel {
    executions: Arc<AtomicUsize>,
    fail: bool,
}

// SAFETY: supports admits equal-length packed CPU F32 spans. Success initializes
// the whole fresh output; failure publishes no output.
unsafe impl Kernel for ProbeKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == F32_DTYPE.identity()
                        && spec.device == CPU_DEVICE
                        && spec.layout.is_contiguous()
                        && spec.layout.byte_offset() == 0
                        && spec.layout.element_stride() == 4
                        && spec.layout.numel() == signature.inputs[0].layout.numel()
                })
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        self.executions.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            return Err(TensorError::new(
                ErrorKind::Index,
                "planted producer failure",
            ));
        }

        let input = call.inputs()[0];
        let length = input.spec().layout.numel();
        if length != 0 {
            // SAFETY: supports proved equal packed F32 spans, and Fresh output is
            // exclusive and disjoint from the initialized input. Both leases are live.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr().cast::<f32>(),
                    call.outputs()[0].as_mut_ptr().cast::<f32>(),
                    length,
                );
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn runtime(fail: bool, executions: &Arc<AtomicUsize>) -> Runtime {
    let mut builder = Runtime::builder()
        .memory_policy(MemoryPolicy::DEFAULT.with_retention(RetentionMode::Fixed))
        .tuning(TuningPolicy::new().with_mode(TuningMode::Disabled))
        .install(BuiltinCpuProvider)
        .unwrap();
    builder
        .register_operation::<WriteProbe>(OperationSpec {
            identity: PRODUCER,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: PRODUCER,
                identity: KernelIdentity {
                    name: "host_write_probe_cpu",
                    version: "1.0.0",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            ProbeKernel {
                executions: Arc::clone(executions),
                fail,
            },
        )
        .unwrap();

    builder.build().unwrap()
}

fn checkouts(runtime: &Runtime) -> u64 {
    let diagnostics = runtime.memory_diagnostics();
    diagnostics.hits + diagnostics.misses
}

#[test]
fn try_write_refuses_deferred_inputs_without_execution_or_checkout() {
    let _guard = no_grad();
    for fail in [false, true] {
        for shared in [false, true] {
            let executions = Arc::new(AtomicUsize::new(0));
            let runtime = runtime(fail, &executions);
            runtime.enter(|| {
                let mut tensor = plain(&[1.0, 2.0]).apply(WriteProbe).unwrap();
                let alias = shared.then(|| tensor.clone());
                let before = checkouts(&runtime);
                let mut callbacks = 0;

                assert_eq!(
                    kind(tensor.try_write::<f32, _>(|_| callbacks += 1)),
                    ErrorKind::Allocation
                );
                assert_eq!(callbacks, 0);
                assert_eq!(executions.load(Ordering::Relaxed), 0);
                assert_eq!(checkouts(&runtime), before);

                // Refusal leaves the producer deferred and its eventual verdict intact.
                if fail {
                    assert_eq!(kind(tensor.eval()), ErrorKind::Index);
                    if let Some(alias) = alias {
                        assert_eq!(kind(alias.eval()), ErrorKind::Index);
                    }
                } else {
                    assert_eq!(values(&tensor), [1.0, 2.0]);
                    if let Some(alias) = alias {
                        assert_eq!(values(&alias), [1.0, 2.0]);
                    }
                }

                assert_eq!(executions.load(Ordering::Relaxed), 1);
                assert_eq!(checkouts(&runtime), before + 1);
            });
        }
    }
}

#[test]
fn host_write_realizes_deferred_inputs_before_calling_the_body() {
    let _guard = no_grad();
    for shared in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let runtime = runtime(false, &executions);
        runtime.enter(|| {
            let mut tensor = plain(&[1.0, 2.0]).apply(WriteProbe).unwrap();
            let alias = shared.then(|| tensor.clone());
            let before = checkouts(&runtime);
            let mut callbacks = 0;
            assert_eq!(executions.load(Ordering::Relaxed), 0);

            tensor
                .host_write::<f32, _>(|elements| {
                    callbacks += 1;
                    assert_eq!(elements, [1.0, 2.0]);
                    elements[1] = 0.5;
                })
                .unwrap();

            assert_eq!(callbacks, 1);
            assert_eq!(executions.load(Ordering::Relaxed), 1);
            // The producer's weak destination prevents Rc exclusivity even when
            // there is no alias: one output checkout, then one copy-on-write.
            assert_eq!(checkouts(&runtime), before + 2);
            assert_eq!(values(&tensor), [1.0, 0.5]);

            if let Some(alias) = alias {
                assert_eq!(values(&alias), [1.0, 2.0]);
            }

            tensor.try_write::<f32, _>(|_| callbacks += 1).unwrap();
            assert_eq!(callbacks, 2);
            assert_eq!(executions.load(Ordering::Relaxed), 1);
            assert_eq!(checkouts(&runtime), before + 2);
        });
    }
}

#[test]
fn host_write_preserves_producer_errors_and_try_write_refuses_recorded_failure() {
    let _guard = no_grad();
    for shared in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let runtime = runtime(true, &executions);
        runtime.enter(|| {
            let mut tensor = plain(&[1.0, 2.0]).apply(WriteProbe).unwrap();
            let alias = shared.then(|| tensor.clone());
            let before = checkouts(&runtime);
            let mut callbacks = 0;

            for _ in 0..2 {
                let error = tensor.host_write::<f32, _>(|_| callbacks += 1).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Index);
                assert_eq!(error.message(), "planted producer failure");
                assert_eq!(
                    kind(tensor.try_write::<f32, _>(|_| callbacks += 1)),
                    ErrorKind::Allocation
                );
                assert_eq!(kind(tensor.eval()), ErrorKind::Index);
                assert_eq!(kind(tensor.to_vec::<f32>()), ErrorKind::Index);
                assert_eq!(callbacks, 0);
                assert_eq!(executions.load(Ordering::Relaxed), 1);
                assert_eq!(checkouts(&runtime), before + 1);
            }

            if let Some(alias) = alias {
                assert_eq!(kind(alias.eval()), ErrorKind::Index);
            }
        });
    }
}

#[test]
fn ready_writes_require_exclusivity_and_only_host_write_copies() {
    let _guard = no_grad();
    for shared in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let runtime = runtime(false, &executions);
        runtime.enter(|| {
            let mut tensor = plain(&[1.0, 2.0]);
            let alias = shared.then(|| tensor.clone());
            let before = checkouts(&runtime);
            let mut callbacks = 0;

            let result = tensor.try_write::<f32, _>(|elements| {
                callbacks += 1;
                assert_eq!(elements, [1.0, 2.0]);
                elements[0] = 9.0;
            });
            if shared {
                assert_eq!(kind(result), ErrorKind::Allocation);
                assert_eq!(callbacks, 0);
            } else {
                result.unwrap();
                assert_eq!(callbacks, 1);
            }
            assert_eq!(checkouts(&runtime), before);

            tensor
                .host_write::<f32, _>(|elements| {
                    callbacks += 1;
                    assert_eq!(elements[1], 2.0);
                    elements[0] = 9.0;
                })
                .unwrap();
            tensor
                .try_write::<f32, _>(|elements| {
                    callbacks += 1;
                    elements[1] = 7.0;
                })
                .unwrap();

            assert_eq!(callbacks, if shared { 2 } else { 3 });
            assert_eq!(executions.load(Ordering::Relaxed), 0);
            assert_eq!(checkouts(&runtime), before + u64::from(shared));
            assert_eq!(values(&tensor), [9.0, 7.0]);
            if let Some(alias) = alias {
                assert_eq!(values(&alias), [1.0, 2.0]);
            }
        });
    }
}

#[test]
fn gradient_and_native_checks_precede_readiness_and_producer_errors() {
    let _guard = no_grad();
    let executions = Arc::new(AtomicUsize::new(0));
    let runtime = runtime(true, &executions);
    runtime.enter(|| {
        let mut tensor = plain(&[1.0, 2.0]).apply(WriteProbe).unwrap();
        let mut callbacks = 0;

        for failed in [false, true] {
            if failed {
                assert_eq!(kind(tensor.eval()), ErrorKind::Index);
            }
            let before = checkouts(&runtime);
            {
                let _recording = enable_grad();
                assert_eq!(
                    kind(tensor.try_write::<f64, _>(|_| callbacks += 1)),
                    ErrorKind::Gradient
                );
                assert_eq!(
                    kind(tensor.host_write::<f64, _>(|_| callbacks += 1)),
                    ErrorKind::Gradient
                );
            }
            assert_eq!(
                kind(tensor.try_write::<f64, _>(|_| callbacks += 1)),
                ErrorKind::Dtype
            );
            assert_eq!(
                kind(tensor.host_write::<f64, _>(|_| callbacks += 1)),
                ErrorKind::Dtype
            );

            assert_eq!(callbacks, 0);
            assert_eq!(executions.load(Ordering::Relaxed), usize::from(failed));
            assert_eq!(checkouts(&runtime), before);
        }
    });
}
