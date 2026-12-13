//! Same-name provider requirements and forcing use descriptor identity, not catalog order.

use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::kernel::{
    DispatchMode, Kernel, KernelCall, KernelFeature, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuThreading, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};

const SHARED: KernelIdentity = KernelIdentity {
    name: "qualified_probe",
    version: "1.0.0",
};
const PORTABLE: KernelIdentity = KernelIdentity {
    name: "portable_probe",
    version: "1.0.0",
};
const OPERATIONS: [OperationIdentity; 2] = [
    OperationIdentity {
        name: "qualified_first",
        version: "1.0.0",
    },
    OperationIdentity {
        name: "qualified_second",
        version: "1.0.0",
    },
];
const FIRST: KernelFeature = KernelFeature::new("probe-first");
const SECOND: KernelFeature = KernelFeature::new("probe-second");
const THIRD: KernelFeature = KernelFeature::new("probe-third");
const FOURTH: KernelFeature = KernelFeature::new("probe-fourth");
const POISON: KernelFeature = KernelFeature::new("ambiguous-label-must-not-mutate");
const REQUIREMENTS: [&[KernelFeature]; 5] = [&[FIRST, SECOND], &[THIRD], &[FOURTH], &[], &[]];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct FirstProvider;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct SecondProvider;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct PortableProvider;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Probe<const SECOND_OPERATION: bool>;

impl<const SECOND_OPERATION: bool> Operation for Probe<SECOND_OPERATION> {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = &inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

#[derive(Debug)]
struct CountedCopy {
    calls: Arc<[AtomicUsize; 5]>,
    index: usize,
}

// SAFETY: supports admits matching packed CPU F32 ranges with zero offsets.
// Each body copies every logical input byte to the fresh, nonoverlapping output.
// Feature names are synthetic; these bodies never issue specialist instructions.
unsafe impl Kernel for CountedCopy {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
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
                        && spec.layout.element_stride() == size_of::<f32>()
                        && spec.layout.byte_offset() == 0
                })
            && signature.inputs[0].layout.numel() == signature.outputs[0].layout.numel()
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.calls[self.index].fetch_add(1, Ordering::Relaxed);
        let input = call.inputs()[0];
        let output = &mut call.outputs()[0];
        let bytes = output.spec().layout.numel() * size_of::<f32>();

        // SAFETY: supports proves packed equal-sized CPU ranges. The operation
        // declares a fresh output, and the call owns both ranges through return.
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), output.as_mut_ptr(), bytes) };

        Ok(KernelOutcome::Ready)
    }
}

fn builder() -> RuntimeBuilder {
    let mut builder = Runtime::builder()
        .fusion(false)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let spec = |identity| OperationSpec {
        identity,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    };
    builder
        .register_operation::<Probe<false>>(spec(OPERATIONS[0]))
        .unwrap();
    builder
        .register_operation::<Probe<true>>(spec(OPERATIONS[1]))
        .unwrap();

    builder
}

fn specifications(prefer_first: bool) -> [KernelSpec; 5] {
    let first = ProviderIdentity::of::<FirstProvider>("1.0.0");
    let second = ProviderIdentity::of::<SecondProvider>("1.0.0");
    let portable = ProviderIdentity::of::<PortableProvider>("1.0.0");

    let spec = |operation, identity, provider, priority| KernelSpec {
        operation,
        identity,
        provider,
        priority,
    };

    [
        spec(
            OPERATIONS[0],
            SHARED,
            first,
            if prefer_first { 20 } else { 10 },
        ),
        spec(
            OPERATIONS[0],
            SHARED,
            second,
            if prefer_first { 10 } else { 20 },
        ),
        spec(OPERATIONS[1], SHARED, first, 20),
        spec(OPERATIONS[0], PORTABLE, portable, 0),
        spec(OPERATIONS[1], PORTABLE, portable, 0),
    ]
}

fn configured(
    order: (bool, bool),
    disabled: &[KernelFeature],
    mode: DispatchMode,
) -> (Runtime, Arc<[AtomicUsize; 5]>) {
    let mut builder = builder().dispatch_mode(mode).disable_kernel_feature(POISON);
    let calls = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let specs = specifications(order.1);

    for ordinal in 0..specs.len() {
        let index = if order.0 {
            specs.len() - 1 - ordinal
        } else {
            ordinal
        };
        builder
            .register_kernel_with_features(
                specs[index],
                CountedCopy {
                    calls: Arc::clone(&calls),
                    index,
                },
                REQUIREMENTS[index],
            )
            .unwrap();
    }

    let error = builder.label_kernel_feature(SHARED, POISON).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert!(error.message().contains("ambiguous"));

    for &feature in disabled {
        builder = builder.disable_kernel_feature(feature);
    }

    let runtime = builder.build().unwrap();
    for (index, spec) in specs.iter().enumerate() {
        let descriptor = runtime
            .catalog()
            .kernels()
            .iter()
            .find(|kernel| {
                kernel.operation() == spec.operation
                    && kernel.identity() == spec.identity
                    && kernel.provider() == spec.provider
            })
            .unwrap();
        assert_eq!(descriptor.features(), REQUIREMENTS[index]);
    }

    (runtime, calls)
}

fn check<const SECOND_OPERATION: bool>(
    runtime: &Runtime,
    calls: &[AtomicUsize; 5],
    expected: Result<usize, &str>,
) {
    for count in calls {
        count.store(0, Ordering::Relaxed);
    }

    let result = runtime.enter(|| {
        Tensor::from_slice(&[1.0f32, 2.0, 3.0])?
            .apply(Probe::<SECOND_OPERATION>)?
            .to_vec::<f32>()
    });

    match expected {
        Ok(_) => assert_eq!(result.unwrap(), [1.0, 2.0, 3.0]),
        Err(message) => {
            let error = result.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Catalog);
            assert!(error.message().contains(message), "{error}");
        }
    }

    for (index, count) in calls.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Relaxed),
            usize::from(expected == Ok(index))
        );
    }
}

#[test]
fn qualified_kernel_requirements_do_not_overwrite_each_other() {
    let masks: &[&[KernelFeature]] = &[
        &[],
        &[FIRST],
        &[SECOND],
        &[THIRD],
        &[FOURTH],
        &[FIRST, THIRD],
        &[SECOND, THIRD],
        &[FIRST, SECOND, THIRD, FOURTH],
    ];

    for reversed in [false, true] {
        for prefer_first in [false, true] {
            for &disabled in masks {
                let enabled = |index: usize| {
                    REQUIREMENTS[index]
                        .iter()
                        .all(|feature| !disabled.contains(feature))
                };
                let automatic = if prefer_first { [0, 1, 3] } else { [1, 0, 3] }
                    .into_iter()
                    .find(|&index| enabled(index))
                    .unwrap();
                let other_automatic = if enabled(2) { 2 } else { 4 };
                let forced = |index| {
                    if enabled(index) {
                        Ok(index)
                    } else {
                        Err("forced kernel is ineligible")
                    }
                };
                let short = DispatchMode::force(SHARED.name, SHARED.version);
                let requests = [
                    (
                        DispatchMode::automatic(),
                        Ok(automatic),
                        Ok(other_automatic),
                    ),
                    (short.clone(), Err("ambiguous"), forced(2)),
                    (
                        short
                            .clone()
                            .require_provider(ProviderIdentity::of::<FirstProvider>("1.0.0")),
                        forced(0),
                        forced(2),
                    ),
                    (
                        short
                            .clone()
                            .require_provider(ProviderIdentity::of::<SecondProvider>("1.0.0")),
                        forced(1),
                        Ok(other_automatic),
                    ),
                    (
                        DispatchMode::force(PORTABLE.name, PORTABLE.version),
                        Ok(3),
                        Ok(4),
                    ),
                    (
                        short.require_provider(ProviderIdentity::of::<FirstProvider>("2.0.0")),
                        Err("not registered"),
                        Err("not registered"),
                    ),
                ];
                for (mode, first, second) in requests {
                    let (runtime, calls) = configured((reversed, prefer_first), disabled, mode);
                    check::<false>(&runtime, &calls, first);
                    check::<true>(&runtime, &calls, second);
                }
            }
        }
    }
}

#[test]
fn unambiguous_feature_labels_accumulate_requirements() {
    for disabled in [FIRST, SECOND] {
        let mut builder = builder().disable_kernel_feature(disabled);
        let calls = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));

        for index in [0, 3] {
            builder
                .register_kernel(
                    specifications(true)[index],
                    CountedCopy {
                        calls: Arc::clone(&calls),
                        index,
                    },
                )
                .unwrap();
        }

        for feature in [FIRST, SECOND, FIRST] {
            builder.label_kernel_feature(SHARED, feature).unwrap();
        }

        let missing = builder
            .label_kernel_feature(
                KernelIdentity {
                    name: "missing_probe",
                    version: "1.0.0",
                },
                POISON,
            )
            .unwrap_err();
        assert!(missing.message().contains("not registered"));

        let runtime = builder.build().unwrap();
        let descriptor = runtime
            .catalog()
            .kernels()
            .iter()
            .find(|kernel| kernel.identity() == SHARED)
            .unwrap();
        assert_eq!(descriptor.features(), &[FIRST, SECOND]);
        check::<false>(&runtime, &calls, Ok(3));
    }
}

#[test]
fn feature_labels_reject_cross_operation_ambiguity() {
    let mut builder = builder().disable_kernel_feature(POISON);
    let calls = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));

    for index in [0, 2] {
        builder
            .register_kernel_with_features(
                specifications(true)[index],
                CountedCopy {
                    calls: Arc::clone(&calls),
                    index,
                },
                REQUIREMENTS[index],
            )
            .unwrap();
    }

    let error = builder.label_kernel_feature(SHARED, POISON).unwrap_err();
    assert!(error.message().contains("ambiguous"));

    let runtime = builder.build().unwrap();
    check::<false>(&runtime, &calls, Ok(0));
    check::<true>(&runtime, &calls, Ok(2));
}

#[test]
fn qualified_schedule_does_not_bind_another_operations_provider() {
    let mode = DispatchMode::force_schedule(
        (SHARED.name, SHARED.version),
        ("missing-provider-schedule", 1),
    )
    .require_provider(ProviderIdentity::of::<SecondProvider>("1.0.0"));
    let (runtime, calls) = configured((false, true), &[], mode);

    check::<false>(&runtime, &calls, Err("forced configuration is ineligible"));
    check::<true>(&runtime, &calls, Ok(2));
}
