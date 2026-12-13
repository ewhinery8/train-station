//! Ordered host callbacks and source-order checks for unprojected definitions.
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use crate::kernels::SquareCpuScalarKernel;
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::ops::{Add, Square};
use crate::plan::{
    Choice, CompileOptions, DeclineReason, Dimension, Fusion, Specialization, SpecializationPolicy,
    compile::shape::ShapeProgram,
    compile::tests::{builder_with, ramp},
};
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading, ProviderIdentity};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ProjectionProbe((u8, bool));

impl Operation for ProjectionProbe {
    type Attributes = (u8, bool);
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.0
    }

    fn infer(
        _: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        Square::infer(&(), inputs)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([attributes.0, u8::from(attributes.1)]))
    }
}

#[derive(Debug)]
struct ProjectionProbeKernel(Arc<CallLog>);

/// Lock-free ordered record of the callbacks the probe operation ran.
#[derive(Debug, Default)]
pub(in super::super) struct CallLog {
    len: AtomicUsize,
    slots: [AtomicU8; 8],
}

impl CallLog {
    fn push(&self, ordinal: u8) {
        let slot = self.len.fetch_add(1, Ordering::AcqRel);
        self.slots[slot].store(ordinal, Ordering::Release);
    }

    pub(in super::super) fn clear(&self) {
        self.len.store(0, Ordering::Release);
    }

    pub(in super::super) fn snapshot(&self) -> Vec<u8> {
        let len = self.len.load(Ordering::Acquire);
        self.slots[..len]
            .iter()
            .map(|slot| slot.load(Ordering::Acquire))
            .collect()
    }
}

// SAFETY: successful execution and support checks delegate to the scalar square
// kernel. Failure occurs before any output write and publishes no output.
unsafe impl Kernel for ProjectionProbeKernel {
    type Attributes = (u8, bool);

    fn supports(&self, _: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        SquareCpuScalarKernel.supports(&(), signature)
    }

    fn configurations(
        &self,
        _: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        SquareCpuScalarKernel.configurations(&(), query)
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        self.0.push(attributes.0);

        if attributes.1 {
            return Err(TensorError::new(
                ErrorKind::Execution,
                format!("unprojected callback {} failed", attributes.0),
            ));
        }
        SquareCpuScalarKernel.run(&(), call)
    }
}

pub(in super::super) fn probe_runtime() -> (Runtime, Arc<CallLog>) {
    let callbacks = Arc::new(CallLog::default());

    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::NONE)
        .install(BuiltinCpuProvider)
        .unwrap();

    let identity = OperationIdentity {
        name: "unprojected_callback",
        version: "1",
    };

    builder
        .register_operation::<ProjectionProbe>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::HOST_CALLBACK,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "unprojected_callback_cpu",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<ProjectionProbeKernel>("1"),
            },
            ProjectionProbeKernel(Arc::clone(&callbacks)),
        )
        .unwrap();

    (builder.build().unwrap(), callbacks)
}

pub(in super::super) fn probe_source(runtime: &Runtime, first_failure: Option<u8>) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let input = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();

    let sum = builder.operation(Add, &[input, input]).unwrap()[0];
    for ordinal in 1..=3 {
        let fails = first_failure.is_some_and(|first| ordinal >= first);
        builder
            .operation(ProjectionProbe((ordinal, fails)), &[sum])
            .unwrap();
    }

    builder.finish(&[]).unwrap()
}

#[test]
fn empty_projection_preserves_source_order() {
    let (runtime, callbacks) = probe_runtime();
    runtime.enter(|| {
        let input = ramp(&[2048], 0.125);

        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
            .unwrap();
        builder.operation(Add, &[slot, slot]).unwrap();
        let add = builder.finish(&[]).unwrap();

        for (definition, expected_calls, fails) in [
            (add, vec![], false),
            (probe_source(&runtime, None), vec![1, 2, 3], false),
            (probe_source(&runtime, Some(1)), vec![1], true),
            (probe_source(&runtime, Some(2)), vec![1, 2], true),
        ] {
            assert!(ShapeProgram::build(&definition, 128).is_none());
            callbacks.clear();
            let expected = definition.apply_unfused(&runtime, &[&input]);

            assert_eq!(expected.is_err(), fails);
            assert_eq!(callbacks.snapshot(), expected_calls);

            for policy in [
                SpecializationPolicy::Disabled,
                SpecializationPolicy::Preferred,
                SpecializationPolicy::Required,
            ] {
                for exact in [false, true] {
                    callbacks.clear();
                    let mut options = CompileOptions::new().policy(policy);
                    if exact {
                        options = options.specialize(Specialization::Exact(Box::from([
                            crate::plan::compile::tests::spec(&input),
                        ])));
                    }
                    let compiled = runtime.compile(&definition, options);

                    assert!(callbacks.snapshot().is_empty());

                    if policy == SpecializationPolicy::Required {
                        let error = compiled.err().unwrap();

                        assert_eq!(error.kind(), ErrorKind::Catalog);
                        assert_eq!(
                            error.message(),
                            "required specialization produced no variant"
                        );
                        continue;
                    }

                    let compiled = compiled.unwrap();
                    let report = compiled.report().unwrap();

                    assert!(report.variants().is_empty());
                    assert_eq!(report.declined().len(), 1);
                    assert_eq!(
                        report.declined()[0].reason(),
                        if policy == SpecializationPolicy::Disabled {
                            DeclineReason::Disabled
                        } else {
                            DeclineReason::Ineligible
                        }
                    );
                    assert_eq!(
                        compiled.explain(&[&input]).unwrap().choice(),
                        Choice::Fallback
                    );
                    assert!(callbacks.snapshot().is_empty());

                    let result = compiled.apply(&[&input]);

                    match (&expected, result) {
                        (Ok(source), Ok(outputs)) => {
                            assert!(source.is_empty());
                            assert!(outputs.is_empty());
                        }
                        (Err(source), Err(error)) => {
                            assert_eq!(error.kind(), source.kind());
                            assert_eq!(error.message(), source.message());
                        }
                        _ => panic!("source and compiled outcomes differ"),
                    }
                    assert_eq!(callbacks.snapshot(), expected_calls);
                }
            }
        }
    });
}
