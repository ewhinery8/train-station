//! Public compilation acceptance: an independent generator, custom and opaque operations.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::{Choice, CompileOptions, Dimension, Fusion, Producer, Specialization};
use train_station::runtime::{
    CPU_DEVICE, CpuExecutionOptions, CpuExecutor, CpuThreading, Provider, ProviderIdentity,
};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};
use train_station_validation::developer::fusion::{AddMul, ExampleProvider, definition};
use train_station_validation::developer::generator::{GeneratorProbe, GeneratorProvider};

fn builder() -> RuntimeBuilder {
    let options = CpuExecutionOptions::new()
        .with_max_workers(2)
        .with_threading(CpuThreading::CallerOnly);
    Runtime::builder()
        .cpu_executor(Arc::new(CpuExecutor::try_new(options.clone()).unwrap()))
        .cpu_execution(options)
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)
        .unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn ramp(shape: &[usize], scale: f32) -> Tensor {
    Tensor::from_iter(
        (0..shape.iter().product::<usize>()).map(|i| i as f32 * scale - 1.0),
        shape,
    )
    .unwrap()
}

fn small_limits() -> train_station::plan::CompileLimits {
    train_station::plan::CompileLimits {
        min_elements: 1,
        ..train_station::plan::CompileLimits::DEFAULT
    }
}

#[test]
fn independent_generator_serves_runtime_extents_and_owns_its_code() {
    let probe = GeneratorProbe::default();

    let runtime = builder()
        .install(ExampleProvider)
        .unwrap()
        .install(GeneratorProvider(probe.clone()))
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let fusion = definition(&runtime, 2, false).unwrap();
        let compiled = runtime
            .compile(&fusion, CompileOptions::new().limits(small_limits()))
            .unwrap();

        let variants = compiled.report().unwrap().variants();
        assert_eq!(variants.len(), 1);
        assert!(matches!(variants[0].producer(), Producer::Generator(_)));
        assert_eq!(probe.generated.load(Ordering::SeqCst), 1);

        drop(fusion);

        for shape in [[0usize, 3], [1, 1], [2, 3], [5, 2], [7, 9], [3, 700]] {
            let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            let expected = bits(&x.add(&y).unwrap().mul(&z).unwrap());
            assert_eq!(bits(&out[0]), expected, "{shape:?}");

            let empty = shape[0] * shape[1] == 0;
            assert_eq!(
                matches!(
                    compiled.explain(&[&x, &y, &z]).unwrap().choice(),
                    Choice::Variant(_)
                ),
                !empty
            );
        }

        assert_eq!(probe.generated.load(Ordering::SeqCst), 1);
        assert!(probe.runs.load(Ordering::SeqCst) >= 5);

        // An entry failure propagates once from apply; the next call recovers.
        let shape = [4usize, 4];
        let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

        probe.fail.store(true, Ordering::SeqCst);
        let runs = probe.runs.load(Ordering::SeqCst);

        let error = compiled.apply(&[&x, &y, &z]).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(probe.runs.load(Ordering::SeqCst), runs + 1);

        probe.fail.store(false, Ordering::SeqCst);
        assert!(compiled.apply(&[&x, &y, &z]).is_ok());
        assert!(!probe.dropped.load(Ordering::SeqCst));
        drop(compiled);
    });

    drop(runtime);
    assert!(
        probe.dropped.load(Ordering::SeqCst),
        "entry freed with its owner"
    );
}

#[test]
fn registered_lowerings_serve_exact_variants() {
    let runtime = builder().install(ExampleProvider).unwrap().build().unwrap();
    runtime.enter(|| {
        let shape = [8usize, 9];
        let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

        let spec = |tensor: &Tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            )
        };

        let fusion = definition(&runtime, 2, false).unwrap();
        let compiled = runtime
            .compile(
                &fusion,
                CompileOptions::new().specialize(Specialization::Exact(Box::from([
                    spec(&x),
                    spec(&y),
                    spec(&z),
                ]))),
            )
            .unwrap();
        assert_eq!(
            compiled.report().unwrap().variants()[0].producer(),
            Producer::Lowering
        );

        runtime.clear_selected_paths();
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(runtime.selected_paths()[0].name, "example_add_mul_packed");
        assert_eq!(bits(&out[0]), bits(&x.add(&y).unwrap().mul(&z).unwrap()));
    });
}

#[test]
fn custom_operations_fail_the_shape_program_and_keep_complete_fallback() {
    let runtime = builder().install(ExampleProvider).unwrap().build().unwrap();
    runtime.enter(|| {
        let dimensions = [Dimension::Runtime(0), Dimension::Runtime(1)];
        let mut builder = Fusion::builder(&runtime);

        let slots: Vec<_> = (0..3)
            .map(|_| {
                builder
                    .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
                    .unwrap()
            })
            .collect();

        let product = builder.operation(AddMul, &slots).unwrap()[0];
        let fusion = builder.finish(&[product]).unwrap();
        let compiled = runtime.compile(&fusion, CompileOptions::new()).unwrap();

        assert!(compiled.report().unwrap().variants().is_empty());
        assert!(!compiled.report().unwrap().declined().is_empty());

        let shape = [40usize, 40];
        let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        let direct = fusion.apply(&runtime, &[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), bits(&direct[0]));
    });
}

/// Copies one packed F32 input; deliberately without a canonical key.
#[derive(Clone, Copy)]
struct Opaque;
impl Operation for Opaque {
    type Attributes = ();
    type Output = Tensor;
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(inputs[0].shape(), 4)?,
            CPU_DEVICE,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

struct OpaqueKernel;
// SAFETY: supports admits packed F32 only; run reads the input span and initializes the
// whole fresh output.
unsafe impl Kernel for OpaqueKernel {
    type Attributes = ();
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.inputs[0].layout.is_contiguous()
            && signature.inputs[0].dtype == F32_DTYPE.identity()
            && signature.outputs[0].layout.is_contiguous()
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let count = call.inputs()[0].spec().layout.numel();
        let source = call.inputs()[0].as_ptr().cast::<f32>();
        let target = call.outputs()[0].as_mut_ptr().cast::<f32>();
        // SAFETY: packed span validated by `supports`; the output is exclusively ours.
        unsafe { std::ptr::copy_nonoverlapping(source, target, count) };
        Ok(KernelOutcome::Ready)
    }
}

struct OpaqueProvider;
impl Provider for OpaqueProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let identity = OperationIdentity {
            name: "opaque_copy",
            version: "1",
        };

        builder.register_operation::<Opaque>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })?;

        builder.register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "opaque_copy_cpu",
                    version: "1",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Self>("1"),
            },
            OpaqueKernel,
        )
    }
}

#[test]
fn opaque_definitions_compile_without_specialization_and_stay_uncached() {
    let runtime = builder().install(OpaqueProvider).unwrap().build().unwrap();
    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
            .unwrap();
        let copied = builder.operation(Opaque, &[slot]).unwrap()[0];
        let fusion = builder.finish(&[copied]).unwrap();
        assert!(fusion.identity().is_none());

        let before = runtime.plan_cache_stats().entries;
        let compiled = runtime.compile(&fusion, CompileOptions::new()).unwrap();
        assert_eq!(runtime.plan_cache_stats().entries, before);
        assert!(compiled.report().unwrap().variants().is_empty());

        let x = ramp(&[5000], 0.5);
        let out = compiled.apply(&[&x]).unwrap();
        assert_eq!(bits(&out[0]), bits(&x));

        assert!(
            runtime
                .compile(
                    &fusion,
                    CompileOptions::new()
                        .policy(train_station::plan::SpecializationPolicy::Required)
                )
                .is_err()
        );
    });
}
