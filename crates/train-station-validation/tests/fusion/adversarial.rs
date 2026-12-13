//! Adversarial fusion tests: zero-output sources, forged operations and declined lowerings.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::gradtrack::SaveKind;
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Numerics, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::{Lowering, LoweringIdentity, LoweringSpec, Plan, Region};
use train_station::runtime::ProviderIdentity;
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use super::{bits, definition, runtime_builder, spec};
/// Tests run on parallel threads, but `RUNS` and `ZERO_CANDIDATES` are process-wide counters.
/// Each test that resets or asserts on them holds a [`CounterGuard`] for its whole body.
static COUNTERS_BUSY: AtomicBool = AtomicBool::new(false);

struct CounterGuard;

impl CounterGuard {
    fn acquire() -> Self {
        while COUNTERS_BUSY
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }

        Self
    }
}

impl Drop for CounterGuard {
    fn drop(&mut self) {
        COUNTERS_BUSY.store(false, Ordering::Release);
    }
}

static RUNS: AtomicUsize = AtomicUsize::new(0);
static ZERO_CANDIDATES: AtomicUsize = AtomicUsize::new(0);
struct ZeroOutputDecline;
// SAFETY: this bounded metadata observer always declines, without running kernels.
unsafe impl Lowering for ZeroOutputDecline {
    fn lower(&self, _: Region<'_>, _: &Runtime) -> Result<Option<Plan>, TensorError> {
        ZERO_CANDIDATES.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }
}

#[derive(Clone, Copy)]
struct NoOutput(bool);
impl Operation for NoOutput {
    type Attributes = bool;
    type Output = ();
    fn attributes(&self) -> &bool {
        &self.0
    }

    fn infer(_: &bool, _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::Many(Vec::new()))
    }

    fn key(attributes: &bool) -> Option<OperationKey> {
        Some(OperationKey::new([u8::from(*attributes)]))
    }
}

struct NoOutputKernel;
// SAFETY: no output storage exists; the kernel only reports success or failure.
unsafe impl Kernel for NoOutputKernel {
    type Attributes = bool;
    fn supports(&self, _: &bool, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1 && signature.outputs.is_empty()
    }

    fn run(&self, fail: &bool, _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        RUNS.fetch_add(1, Ordering::Relaxed);
        if *fail {
            Err(TensorError::new(
                ErrorKind::Execution,
                "zero-output failure",
            ))
        } else {
            Ok(KernelOutcome::Ready)
        }
    }
}

#[test]
fn pure_zero_output_source_is_completed_and_failure_is_not_skipped() {
    let _counters = CounterGuard::acquire();
    let identity = OperationIdentity {
        name: "no_output",
        version: "1",
    };

    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<NoOutput>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: NoOutput::FAILURE,
            input_arity: Arity::Exact(1),
            aliases: &[],
        })
        .unwrap();
    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "no_output",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<NoOutput>("1"),
            },
            NoOutputKernel,
        )
        .unwrap();
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "zero_decline",
                    version: "1",
                },
                provider: ProviderIdentity::of::<ZeroOutputDecline>("1"),
                priority: 100,
            },
            ZeroOutputDecline,
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32]).unwrap();

        // SAFETY: NoOutput's bool is resolved and discovery is inert. Authoring
        // must reject it because the existing Executable needs an output trigger.
        assert!(unsafe { Plan::operation_for(&runtime, NoOutput(false), &[spec(&[1])]) }.is_err());

        for escape in [false, true] {
            for fail in [false, true] {
                let mut builder =
                    train_station::plan::FusionBuilder::new(&runtime, Default::default());
                let slot = builder.input(spec(&[1])).unwrap();
                assert!(
                    builder
                        .operation(NoOutput(fail), &[slot])
                        .unwrap()
                        .is_empty()
                );

                let outputs = if escape { vec![slot] } else { vec![] };
                let fusion = builder.finish(&outputs).unwrap();

                RUNS.store(0, Ordering::Relaxed);
                ZERO_CANDIDATES.store(0, Ordering::Relaxed);

                let result = fusion.apply(&runtime, &[&input]);
                assert_eq!(result.is_err(), fail);
                assert_eq!(RUNS.load(Ordering::Relaxed), 1);
                assert_eq!(ZERO_CANDIDATES.load(Ordering::Relaxed), usize::from(escape));
            }
        }
    });
}

#[derive(Clone, Copy)]
struct Claim<const KIND: u8>;
impl<const KIND: u8> Operation for Claim<KIND> {
    const FAILURE: FailureBehavior = if KIND == 3 {
        FailureBehavior::ContentFallible
    } else {
        FailureBehavior::ContentTotal
    };
    type Attributes = ();
    type Output = Tensor;
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let shape = if KIND == 0 {
            vec![inputs[0].layout.numel() + 1]
        } else {
            inputs[0].shape().to_vec()
        };
        Ok(InferredOutputs::one(spec(&shape)))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

struct ClaimKernel;
// SAFETY: this fault kernel never publishes Ready; raw writes stay within exclusive output.
unsafe impl Kernel for ClaimKernel {
    type Attributes = ();
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.outputs.len() == 1
            && signature.outputs[0].dtype == F32_DTYPE.identity()
            && signature.outputs[0].layout.is_contiguous()
            && signature.outputs[0].layout.byte_offset() == 0
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        RUNS.fetch_add(1, Ordering::Relaxed);

        if call.outputs()[0].spec().layout.numel() > 0 {
            // SAFETY: the first exclusive fresh F32 output element exists.
            unsafe {
                call.outputs()[0].as_mut_ptr().cast::<f32>().write(99.0);
            }
        }

        Err(TensorError::new(
            ErrorKind::Allocation,
            "injected allocation failure after an unpublished write",
        ))
    }
}

struct ClaimLowering<const KIND: u8>;
// SAFETY: hostile metadata claims are intentionally rejected before run; KIND4
// is an equivalent-shape fault injection and cannot publish an initialized output.
unsafe impl<const KIND: u8> Lowering for ClaimLowering<KIND> {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        assert_eq!(region.nodes().len(), 2);
        assert_eq!(region.inputs().len(), 3);
        assert_eq!(region.specs().len(), 5);
        assert_eq!(region.uses(), [1, 1, 1, 1, 1]);
        assert!(
            region
                .saves()
                .iter()
                .any(|save| save.slot.index() == 3 && save.kind == SaveKind::Tensor)
        );
        assert_eq!(region.effects(), EffectSet::PURE);
        assert_eq!(region.failure(), FailureBehavior::ContentTotal);
        assert!(region.identity().is_some());

        // SAFETY: Claim has resolved unit attributes and inert default discovery.
        // Its intentionally false output metadata is rejected by Fusion validation.
        Ok(Some(unsafe {
            Plan::operation_for(runtime, Claim::<KIND>, region.inputs())?
        }))
    }
}

fn forged<const KIND: u8>() {
    let identity = OperationIdentity {
        name: "claim",
        version: "1",
    };

    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_operation::<Claim<KIND>>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: if KIND == 2 {
                EffectSet::HOST_CALLBACK
            } else {
                EffectSet::PURE
            },
            failure: Claim::<KIND>::FAILURE,
            input_arity: Arity::Exact(3),
            aliases: if KIND == 1 {
                &[OutputAlias::ViewOf { input: 0 }]
            } else {
                &[OutputAlias::Fresh]
            },
        })
        .unwrap();
    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "fault",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Claim<KIND>>("1"),
            },
            ClaimKernel,
        )
        .unwrap();
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "hostile",
                    version: "1",
                },
                provider: ProviderIdentity::of::<Claim<KIND>>("1"),
                priority: 100,
            },
            ClaimLowering::<KIND>,
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let fusion = definition(&runtime, 1, false).unwrap();
        let input = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let result = fusion.apply(&runtime, &[&input, &input, &input]);

        assert!(result.is_err());
        if KIND == 4 {
            assert_eq!(result.err().unwrap().kind(), ErrorKind::Allocation);
        }

        assert_eq!(input.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    });
}

#[test]
fn forged_shape_effect_alias_failure_are_rejected_and_execution_errors_never_replay() {
    let _counters = CounterGuard::acquire();
    RUNS.store(0, Ordering::Relaxed);
    forged::<0>();
    forged::<1>();
    forged::<2>();
    forged::<3>();
    assert_eq!(RUNS.load(Ordering::Relaxed), 0);
    forged::<4>();
    assert_eq!(RUNS.load(Ordering::Relaxed), 1);
}

struct Decline;
static DECLINES: AtomicUsize = AtomicUsize::new(0);
// SAFETY: never replaces the source and never executes tensor kernels/effects.
unsafe impl Lowering for Decline {
    fn lower(&self, _: Region<'_>, _: &Runtime) -> Result<Option<Plan>, TensorError> {
        DECLINES.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }
}

#[test]
fn decline_executes_entire_source_and_numeric_permission_bits_have_distinct_identity() {
    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "decline",
                    version: "1",
                },
                provider: ProviderIdentity::of::<Decline>("1"),
                priority: 1,
            },
            Decline,
        )
        .unwrap();

    let strict = builder.build().unwrap();
    let relaxed = runtime_builder()
        .numerics(Numerics::STRICT.allow_contraction())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let strict_definition = definition(&strict, 1, false).unwrap();
    let relaxed_definition = definition(&relaxed, 1, false).unwrap();

    assert_ne!(
        strict_definition.identity().unwrap().key(),
        relaxed_definition.identity().unwrap().key()
    );

    strict.enter(|| {
        let x = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
        let outputs = strict_definition.apply(&strict, &[&x, &x, &x]).unwrap();
        assert_eq!(bits(&outputs[0]), [2.0f32.to_bits(), 8.0f32.to_bits()]);
        assert_eq!(DECLINES.load(Ordering::Relaxed), 1);
    });
}

#[test]
fn representative_metadata_checks_runtime_relations_against_fixed_dimensions() {
    let runtime = runtime_builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut builder = train_station::plan::Fusion::builder(&runtime);
        let input = builder
            .input_with_dimensions(
                spec(&[2, 3]),
                &[
                    train_station::plan::Dimension::Runtime(0),
                    train_station::plan::Dimension::Runtime(1),
                ],
            )
            .unwrap();
        let weight = builder.input(spec(&[3, 4])).unwrap();
        let output = builder
            .operation(train_station::ops::Matmul::default(), &[input, weight])
            .unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let weight = Tensor::from_iter(std::iter::repeat_n(1.0f32, 12), &[3, 4]).unwrap();
        for rows in [1, 5] {
            let input =
                Tensor::from_iter(std::iter::repeat_n(1.0f32, rows * 3), &[rows, 3]).unwrap();
            assert_eq!(
                fusion.apply(&runtime, &[&input, &weight]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                vec![3.0; rows * 4]
            );
        }

        let bad = Tensor::from_iter(std::iter::repeat_n(1.0f32, 10), &[5, 2]).unwrap();
        runtime.clear_selected_paths();

        assert!(fusion.apply(&runtime, &[&bad, &weight]).is_err());
        assert!(runtime.selected_paths().is_empty());
    });
}
