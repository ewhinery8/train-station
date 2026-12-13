//! Public extension and adversarial composition acceptance (no core visibility).
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::ops::{Add, Mul};
use train_station::plan::{
    DependencyDeclaration, Dimension, Fusion, FusionBuilder, FusionLimits, GradientSupport,
    LoweringIdentity, LoweringSpec,
};
use train_station::runtime::{
    CPU_DEVICE, CpuExecutionOptions, CpuExecutor, CpuThreading, ProviderIdentity,
};
use train_station::tensor::Layout;
use train_station::{
    BackwardOptions, BuiltinCpuProvider, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};
use train_station_validation::developer::fusion::{ExampleProvider, definition};
static DISCOVERIES: AtomicUsize = AtomicUsize::new(0);
fn runtime_builder() -> RuntimeBuilder {
    let options = CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(CpuThreading::CallerOnly);
    Runtime::builder()
        .cpu_executor(Arc::new(CpuExecutor::try_new(options.clone()).unwrap()))
        .cpu_execution(options)
        .dispatch_trace_limit(4096)
}

fn runtime() -> Runtime {
    runtime_builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(ExampleProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn spec(shape: &[usize]) -> TensorSpec {
    TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(shape, 4).unwrap(),
        CPU_DEVICE,
    )
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn public_definition_specializes_fresh_runtime_extents_and_preserves_tracked_saves() {
    let runtime = runtime();
    runtime.enter(|| {
        let fusion = definition(&runtime, 2, false).unwrap();
        for shape in [[0, 3], [1, 1], [2, 3], [5, 2], [7, 9]] {
            let x = Tensor::from_iter(
                (0..shape.iter().product()).map(|i| i as f32 * 0.25 - 1.0),
                &shape,
            )
            .unwrap();
            let y = Tensor::from_iter(std::iter::repeat_n(0.5f32, x.numel()), &shape).unwrap();
            let z = Tensor::from_iter(std::iter::repeat_n(2.0f32, x.numel()), &shape).unwrap();
            runtime.clear_selected_paths();
            let out = fusion.apply(&runtime, &[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), bits(&x.add(&y).unwrap().mul(&z).unwrap()));
            assert_eq!(runtime.selected_paths()[0].name, "example_add_mul_packed");
        }

        let x = Tensor::from_iter((0..6).map(|i| i as f32 - 2.0), &[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let y = Tensor::from_iter(std::iter::repeat_n(0.5f32, 6), &[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let z = Tensor::from_iter(std::iter::repeat_n(2.0f32, 6), &[2, 3])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_iter([0.25f32, -1.0, 2.0, -0.5, 3.0, 0.0], &[2, 3]).unwrap();

        runtime.clear_selected_paths();
        let out = fusion.apply(&runtime, &[&x, &y, &z]).unwrap();

        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "example_add_mul_packed")
        );

        out[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(seed.clone())
                    .with_retain(false),
            )
            .unwrap();

        assert_eq!(bits(&x.grad().unwrap()), bits(&seed.mul(&z).unwrap()));
        assert_eq!(bits(&y.grad().unwrap()), bits(&seed.mul(&z).unwrap()));
        assert_eq!(
            bits(&z.grad().unwrap()),
            bits(&seed.mul(&x.add(&y).unwrap()).unwrap())
        );

        let escaping = definition(&runtime, 2, true).unwrap();
        let out = escaping.apply(&runtime, &[&x, &y, &z]).unwrap();
        out[0].retain_grad().unwrap();
        out[1]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(seed.clone())
                    .with_retain(true),
            )
            .unwrap();
        assert_eq!(bits(&out[0].grad().unwrap()), bits(&seed.mul(&z).unwrap()));

        let wrong = Tensor::from_iter(std::iter::repeat_n(1.0f32, 8), &[2, 4]).unwrap();
        assert!(fusion.apply(&runtime, &[&x, &wrong, &z]).is_err());

        let transposed = x.transpose(0, 1).unwrap();
        let detached = transposed.detach();
        let out = fusion
            .apply(&runtime, &[&detached, &detached, &detached])
            .unwrap();
        assert_eq!(
            bits(&out[0]),
            bits(&detached.add(&detached).unwrap().mul(&detached).unwrap())
        );
    });
}

#[derive(Clone, Copy)]
struct Unknown(u32);
const UNKNOWN: OperationIdentity = OperationIdentity {
    name: "opaque_test_operation",
    version: "7",
};
impl Operation for Unknown {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = u32;
    type Output = Tensor;
    fn attributes(&self) -> &u32 {
        &self.0
    }

    fn infer(_: &u32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::one(spec(inputs[0].shape())))
    }

    fn discover(self, inputs: &[&Tensor]) -> Result<Self, TensorError> {
        if self.0 == 0x7f800001 {
            DISCOVERIES.fetch_add(1, Ordering::Relaxed);

            if inputs[0].numel() == 3 {
                return Err(TensorError::new(
                    train_station::ErrorKind::Shape,
                    "discovery metadata rejection",
                ));
            }
        }

        Ok(self)
    }

    fn key(attributes: &u32) -> Option<OperationKey> {
        if *attributes == 0x7fffffff {
            None
        } else {
            Some(OperationKey::new(attributes.to_le_bytes()))
        }
    }
}

impl Differentiation for Unknown {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);
    fn vjp(_: &u32, _: &[SavedValue], cotangents: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        Ok(vec![cotangents[0].clone()])
    }
}

struct UnknownKernel(Option<Arc<effects::CallLog>>);
// SAFETY: admitted packed F32 input/output spans, all exclusive elements written.
unsafe impl Kernel for UnknownKernel {
    type Attributes = u32;
    fn supports(&self, _: &u32, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 1
            && signature.inputs[0].dtype == F32_DTYPE.identity()
            && signature.inputs[0].layout.is_contiguous()
            && signature.inputs[0].layout.byte_offset() == 0
            && signature.inputs[0].shape() == signature.outputs[0].shape()
    }

    fn run(
        &self,
        attributes: &u32,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if let Some(callbacks) = &self.0 {
            callbacks.push(*attributes);
        }

        let input = call.inputs()[0];
        let n = input.spec().layout.numel();
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for index in 0..n {
            // SAFETY: validated packed initialized input and exclusive output spans.
            unsafe {
                output
                    .add(index)
                    .write(*input.as_ptr().cast::<f32>().add(index) + f32::from_bits(*attributes));
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn unknown(
    builder: &mut RuntimeBuilder,
    callbacks: Option<Arc<effects::CallLog>>,
) -> Result<(), TensorError> {
    builder.register_operation::<Unknown>(OperationSpec {
        identity: UNKNOWN,
        domain: OperationDomain::ANY,
        effects: if callbacks.is_some() {
            EffectSet::HOST_CALLBACK
        } else {
            EffectSet::PURE
        },
        failure: Unknown::FAILURE,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    })?;
    builder.register_kernel(
        KernelSpec {
            operation: UNKNOWN,
            identity: KernelIdentity {
                name: "unknown_kernel",
                version: "1",
            },
            priority: 0,
            provider: ProviderIdentity::of::<Unknown>("1"),
        },
        UnknownKernel(callbacks),
    )?;
    builder.register_differentiation::<Unknown>()?;

    // SAFETY: the kernel and derivative are self-contained and call no operations.
    unsafe {
        builder.register_dependencies::<Unknown>(DependencyDeclaration::NONE)?;
    }
    Ok(())
}

#[test]
fn unknown_fanout_repeated_edges_and_exact_attribute_identity() {
    let mut builder = runtime_builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(ExampleProvider)
        .unwrap();
    unknown(&mut builder, None).unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let build = |attribute| {
            let mut builder = Fusion::builder(&runtime);
            let x = builder.input(spec(&[5])).unwrap();
            let shifted = builder.operation(Unknown(attribute), &[x]).unwrap()[0];
            let y = builder.operation(Add, &[shifted, shifted]).unwrap()[0];
            let z = builder.operation(Mul, &[shifted, y]).unwrap()[0];
            builder.finish(&[z, shifted, z]).unwrap()
        };

        let fusion = build(0.5f32.to_bits());
        let opaque = build(0x7fffffff);
        assert!(opaque.identity().is_none());
        let probe = Tensor::from_slice(&[1.0f32; 5]).unwrap();
        assert!(
            opaque.apply(&runtime, &[&probe]).unwrap()[0]
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.is_nan())
        );

        assert_eq!(fusion.identity(), build(0.5f32.to_bits()).identity());
        assert_ne!(
            build(0.0f32.to_bits()).identity(),
            build((-0.0f32).to_bits()).identity()
        );

        let x = Tensor::from_slice(&[-2.0f32, -1.0, 0.0, 1.0, 2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let out = fusion.apply(&runtime, &[&x]).unwrap();
        assert_eq!(bits(&out[0]), bits(&out[2]));
        let expected: Vec<_> = [-2.0f32, -1.0, 0.0, 1.0, 2.0]
            .map(|x| 2.0 * (x + 0.5) * (x + 0.5))
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(bits(&out[0]), expected);

        out[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&[1.0f32; 5]).unwrap())
                    .with_retain(false),
            )
            .unwrap();

        assert_eq!(
            x.grad().unwrap().to_vec::<f32>().unwrap(),
            [-6.0, -2.0, 2.0, 6.0, 10.0]
        );

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "unknown_kernel")
        );
    });
}

#[test]
fn finite_limits_and_deterministic_priority_ties_decline_or_reject() {
    let runtime = runtime();
    let mut none = FusionBuilder::new(
        &runtime,
        FusionLimits {
            nodes: 0,
            ..FusionLimits::DEFAULT
        },
    );
    let x = none.input(spec(&[1])).unwrap();
    assert!(none.operation(Add, &[x, x]).is_err());
    let mut other = Fusion::builder(&runtime);
    assert!(other.operation(Add, &[x, x]).is_err());

    let mut builder = runtime_builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(ExampleProvider)
        .unwrap();

    let duplicate = LoweringSpec {
        identity: LoweringIdentity {
            name: "tie",
            version: "1",
        },
        provider: ProviderIdentity::of::<Unknown>("1"),
        priority: 10,
    };

    assert!(
        builder
            .register_lowering(
                duplicate,
                train_station_validation::developer::fusion::AddMulLowering
            )
            .is_err()
    );

    runtime.enter(|| {
        for limits in [
            FusionLimits {
                candidates: 0,
                ..FusionLimits::DEFAULT
            },
            FusionLimits {
                rewrites: 0,
                ..FusionLimits::DEFAULT
            },
        ] {
            let mut builder = FusionBuilder::new(&runtime, limits);
            let x = builder.input(spec(&[1])).unwrap();
            let y = builder.operation(Add, &[x, x]).unwrap()[0];
            let z = builder.operation(Mul, &[y, x]).unwrap()[0];
            let fusion = builder.finish(&[z]).unwrap();
            let input = Tensor::from_slice(&[2.0f32]).unwrap();

            assert_eq!(
                fusion.apply(&runtime, &[&input]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                [8.0]
            );
        }
    });
}

#[test]
fn selective_forward_dependencies_are_checked_and_later_gradient_demand_is_rejected() {
    let mut builder = runtime_builder().selective(GradientSupport::None);
    builder.register_dtype(F32_DTYPE).unwrap();
    builder.register_device(CPU_DEVICE).unwrap();
    unknown(&mut builder, None).unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let input = Tensor::from_slice(&[2.0f32]).unwrap();
        let mut builder = Fusion::builder(&runtime);
        let x = builder.input(spec(&[1])).unwrap();
        let y = builder.operation(Unknown(1.0f32.to_bits()), &[x]).unwrap()[0];
        let fusion = builder.finish(&[y]).unwrap();
        let out = fusion.apply(&runtime, &[&input]).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), [3.0]);
        assert!(out[0].clone().requires_grad(true).is_err());
        assert!(out[0].backward().is_err());
    });

    let mut missing = runtime_builder().selective(GradientSupport::None);
    missing.register_dtype(F32_DTYPE).unwrap();
    missing.register_device(CPU_DEVICE).unwrap();
    unknown(&mut missing, None).unwrap(); // SAFETY: duplicate declaration does not change the existing self-contained contract.
    let duplicate =
        unsafe { missing.register_dependencies::<Unknown>(DependencyDeclaration::NONE) };
    assert!(duplicate.is_err());

    let mut full = runtime_builder().selective(GradientSupport::Full);
    full.register_dtype(F32_DTYPE).unwrap();
    full.register_device(CPU_DEVICE).unwrap();
    unknown(&mut full, None).unwrap();
    assert!(full.build().is_err());

    let mut missing = runtime_builder().selective(GradientSupport::None);
    missing.register_dtype(F32_DTYPE).unwrap();
    missing.register_device(CPU_DEVICE).unwrap();
    missing
        .register_operation::<Unknown>(OperationSpec {
            identity: UNKNOWN,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: Unknown::FAILURE,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();
    missing
        .register_kernel(
            KernelSpec {
                operation: UNKNOWN,
                identity: KernelIdentity {
                    name: "unknown_kernel",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Unknown>("1"),
            },
            UnknownKernel(None),
        )
        .unwrap();
    // SAFETY: intentionally named absent dependency tests checked edge resolution.
    unsafe {
        missing
            .register_dependencies::<Unknown>(DependencyDeclaration {
                forward: &[OperationIdentity {
                    name: "absent",
                    version: "1",
                }],
                derivative: &[],
            })
            .unwrap();
    }

    assert!(
        missing
            .build()
            .err()
            .unwrap()
            .to_string()
            .contains("selective dependency is not installed")
    );
}

mod adversarial;
mod effects;
mod optimizer_tests;
mod retained_tests;

#[test]
fn keyable_extension_discovery_runs_once_and_rejection_precedes_kernel_execution() {
    let mut builder = runtime_builder().install(BuiltinCpuProvider).unwrap();
    unknown(&mut builder, None).unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let x = builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
            .unwrap();
        let y = builder.operation(Unknown(0x7f800001), &[x]).unwrap()[0];
        let fusion = builder.finish(&[y]).unwrap();

        DISCOVERIES.store(0, Ordering::Relaxed);
        let input = Tensor::from_slice(&[1.0f32; 3]).unwrap();
        runtime.clear_selected_paths();

        assert!(fusion.apply(&runtime, &[&input]).is_err());
        assert_eq!(DISCOVERIES.load(Ordering::Relaxed), 1);
        assert!(runtime.selected_paths().is_empty());
    });
}
