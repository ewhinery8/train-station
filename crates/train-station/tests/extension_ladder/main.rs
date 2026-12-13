//! One downstream extension climbing every rung of the public ladder: element data,
//! `Operation`, `Kernel` with a tile body, `Differentiation`, `Lowering` and `Generator`.
//!
//! Each rung is optional. A provider that stops at the kernel still has a working
//! operation; a lowering or generator that declines leaves the source operations to run,
//! and an operation without a canonical key (opaque) never reaches either of them.

mod lowering_limits;
mod operational;
mod public_lowering;
mod shapes;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec, TileCall, TileFailure, TileImplementation,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::ops::Add;
use train_station::plan::{
    Choice, CompileOptions, DeclineReason, Dimension, Fusion, Generation, GenerationRequest,
    Generator, GeneratorIdentity, GeneratorSpec, Lowering, LoweringIdentity, LoweringSpec, Plan,
    Producer, Region,
};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};

const SCALE: OperationIdentity = OperationIdentity {
    name: "ladder_scale",
    version: "1",
};
const OPAQUE: OperationIdentity = OperationIdentity {
    name: "ladder_opaque",
    version: "1",
};

/// Multiplies every element by a factor. The canonical key makes it fusion-visible.
#[derive(Clone, Copy)]
struct Scale(f32);

/// The same arithmetic with no canonical key, so no definition containing it has an identity.
#[derive(Clone, Copy)]
struct Opaque(f32);

fn infer_same(inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
    let input = inputs
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Shape, "scale requires one input"))?;

    Ok(InferredOutputs::one(TensorSpec::new(
        input.dtype,
        Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
        input.device,
    )))
}

impl Operation for Scale {
    type Attributes = f32;
    type Output = Tensor;

    fn attributes(&self) -> &f32 {
        &self.0
    }

    fn infer(_: &f32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        infer_same(inputs)
    }

    fn key(factor: &f32) -> Option<OperationKey> {
        Some(OperationKey::new(factor.to_bits().to_le_bytes()))
    }
}

impl Operation for Opaque {
    type Attributes = f32;
    type Output = Tensor;

    fn attributes(&self) -> &f32 {
        &self.0
    }

    fn infer(_: &f32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        infer_same(inputs)
    }

    fn key(_: &f32) -> Option<OperationKey> {
        None
    }
}

// The derivative rung: d(factor * x) = factor * cotangent. Nothing is saved.
impl Differentiation for Scale {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        factor: &f32,
        _: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        Ok(vec![cotangents[0].mul(&Tensor::scalar(*factor)?)?])
    }
}

/// Packed native F32 in, same-shaped packed F32 out.
fn is_packed_f32(signature: KernelSignature<'_>) -> bool {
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
                    && spec.layout.element_stride() == 4
                    && spec.shape() == signature.outputs[0].shape()
            })
}

fn scale_tile(factor: &f32, call: TileCall<'_>) -> Result<(), TileFailure> {
    let (inputs, output, _) = call.into_parts();
    for (input, output) in inputs[0].iter().zip(output) {
        output.write(*input * *factor);
    }

    Ok(())
}

/// Shared by both operations: their attributes are the same `f32` factor.
struct ScaleKernel;

// SAFETY: `is_packed_f32` establishes initialized native F32 spans of equal length and an
// exclusive fresh output; every output element is written once and nothing is retained.
unsafe impl Kernel for ScaleKernel {
    type Attributes = f32;

    const TILE: Option<TileImplementation<f32>> = Some(TileImplementation {
        supports: |_, signature| is_packed_f32(signature),
        run: scale_tile,
        pair: None,
    });

    fn supports(&self, _: &f32, signature: KernelSignature<'_>) -> bool {
        is_packed_f32(signature)
    }

    fn run(&self, factor: &f32, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let source = call.inputs()[0];
        let count = source.spec().layout.numel();

        for index in 0..count {
            // SAFETY: `supports` proved packed aligned F32 input and an exclusive output.
            unsafe {
                let value = source
                    .as_ptr()
                    .add(source.spec().layout.byte_offset())
                    .cast::<f32>()
                    .add(index)
                    .read();
                call.outputs()[0]
                    .as_mut_ptr()
                    .cast::<f32>()
                    .add(index)
                    .write(value * *factor);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

/// Counts consultations so tests can say which rungs the runtime reached.
#[derive(Clone, Default)]
struct Visits {
    lowerings: Arc<AtomicUsize>,
    generators: Arc<AtomicUsize>,
}

/// Declines every region: unknown semantics must decline rather than guess.
struct DecliningLowering(Visits);

// SAFETY: it never returns a plan, so no source operation is replaced.
unsafe impl Lowering for DecliningLowering {
    fn lower(&self, _: Region<'_>, _: &Runtime) -> Result<Option<Plan>, TensorError> {
        self.0.lowerings.fetch_add(1, Ordering::Relaxed);

        Ok(None)
    }
}

/// Declines before any effect, so compilation keeps the source operations.
struct DecliningGenerator(Visits);

impl Generator for DecliningGenerator {
    fn generate(&self, _: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        self.0.generators.fetch_add(1, Ordering::Relaxed);

        Ok(Generation::Declined("ladder generator has no schedule"))
    }
}

struct LadderProvider(Visits);

impl Provider for LadderProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let provider = ProviderIdentity::of::<Self>("1");
        let spec = |identity| OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        };

        builder.register_operation::<Scale>(spec(SCALE))?;
        builder.register_operation::<Opaque>(spec(OPAQUE))?;

        for (operation, name) in [(SCALE, "ladder_scale_cpu"), (OPAQUE, "ladder_opaque_cpu")] {
            builder.register_kernel(
                KernelSpec {
                    operation,
                    identity: KernelIdentity { name, version: "1" },
                    priority: DEFAULT_KERNEL_PRIORITY,
                    provider,
                },
                ScaleKernel,
            )?;
        }

        builder.register_differentiation::<Scale>()?;
        builder.register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "ladder_lowering",
                    version: "1",
                },
                provider,
                priority: 1,
            },
            DecliningLowering(self.0.clone()),
        )?;
        builder.register_generator(
            GeneratorSpec {
                identity: GeneratorIdentity {
                    name: "ladder_generator",
                    version: "1",
                },
                provider,
                priority: 1,
            },
            DecliningGenerator(self.0.clone()),
        )
    }
}

fn ladder_runtime(visits: &Visits, fusion: bool) -> Runtime {
    Runtime::builder()
        .fusion(fusion)
        .install(BuiltinCpuProvider)
        .expect("builtin provider")
        .install(LadderProvider(visits.clone()))
        .expect("ladder provider")
        .build()
        .expect("freeze catalog")
}

/// `scale(x) + y` over one runtime-labelled axis.
fn scaled_sum(
    runtime: &Runtime,
    scale: impl Operation<Output = Tensor> + Clone + Send + Sync,
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let dimensions = [Dimension::Runtime(0)];
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);

    let x = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();
    let y = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();

    let scaled = builder.operation(scale, &[x]).unwrap()[0];
    let sum = builder.operation(Add, &[scaled, y]).unwrap()[0];

    builder.finish(&[sum]).unwrap()
}

fn ramp(length: usize) -> Tensor {
    Tensor::from_iter((0..length).map(|index| index as f32 - 3.0), &[length]).unwrap()
}

#[test]
fn kernel_tile_and_derivative_agree_with_fusion_on_and_off() {
    for fusion in [false, true] {
        let runtime = ladder_runtime(&Visits::default(), fusion);
        runtime.enter(|| {
            // Above the tile threshold so the tile body is a candidate when fusion is on.
            let length = 2048;
            let leaf = ramp(length).requires_grad(true).unwrap();
            let output = leaf.apply(Scale(2.5)).unwrap();
            let expected: Vec<f32> = (0..length)
                .map(|index| (index as f32 - 3.0) * 2.5)
                .collect();
            assert_eq!(output.to_vec::<f32>().unwrap(), expected, "fusion {fusion}");

            output.sum().unwrap().backward().unwrap();
            let gradient = leaf
                .grad()
                .expect("registered derivative records a gradient");
            assert_eq!(
                gradient.to_vec::<f32>().unwrap(),
                vec![2.5; length],
                "fusion {fusion}"
            );
        });
    }
}

#[test]
fn declining_lowering_and_generator_leave_the_source_operations() {
    let visits = Visits::default();
    let runtime = ladder_runtime(&visits, true);
    runtime.enter(|| {
        let definition = scaled_sum(&runtime, Scale(2.0));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        assert!(
            visits.generators.load(Ordering::Relaxed) > 0,
            "a keyed definition reaches the generator"
        );

        let report = compiled.report().unwrap();
        assert!(
            report
                .variants()
                .iter()
                .all(|variant| variant.producer() == Producer::InterpretedTiles)
        );
        assert!(report.declined().iter().any(|declined| matches!(
            declined.reason(),
            DeclineReason::Generator { reason, .. } if reason == "ladder generator has no schedule"
        )));

        // The default interpreted tiles run the extension's own tile body for a large
        // input; a tiny one misses every guard and runs the source operations.
        for (length, runs_variant) in [(4096, true), (8, false)] {
            let (x, y) = (ramp(length), ramp(length));
            let choice = compiled.explain(&[&x, &y]).unwrap().choice();
            assert_eq!(
                matches!(choice, Choice::Variant(_)),
                runs_variant,
                "{length}"
            );

            let output = compiled.apply(&[&x, &y]).unwrap();
            let expected: Vec<f32> = (0..length).map(|i| (i as f32 - 3.0) * 3.0).collect();
            assert_eq!(output[0].to_vec::<f32>().unwrap(), expected, "{length}");
        }
        assert!(visits.lowerings.load(Ordering::Relaxed) > 0);
    });
}

#[test]
fn opaque_operation_runs_through_its_fallback_without_the_upper_rungs() {
    let visits = Visits::default();
    let runtime = ladder_runtime(&visits, true);
    runtime.enter(|| {
        let definition = scaled_sum(&runtime, Opaque(2.0));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        assert_eq!(visits.generators.load(Ordering::Relaxed), 0);
        assert_eq!(visits.lowerings.load(Ordering::Relaxed), 0);

        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .all(|declined| declined.reason() == DeclineReason::Opaque)
        );

        let (x, y) = (ramp(4096), ramp(4096));
        let output = compiled.apply(&[&x, &y]).unwrap();
        let expected: Vec<f32> = (0..4096).map(|i| (i as f32 - 3.0) * 3.0).collect();
        assert_eq!(output[0].to_vec::<f32>().unwrap(), expected);

        // Eager use of the same opaque operation is unaffected by fusion.
        let eager = ramp(2048)
            .apply(Opaque(0.5))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let expected: Vec<f32> = (0..2048).map(|i| (i as f32 - 3.0) * 0.5).collect();
        assert_eq!(eager, expected);
    });
}

#[test]
fn private_options_build_and_preserve_seeded_gradient_behavior() {
    use train_station::{
        BackwardOptions, ConvOptions, ConvPadding, GradientOptions, TensorOptions,
    };

    let runtime = ladder_runtime(&Visits::default(), false);
    runtime.enter(|| {
        let device = *runtime.cpu_device().unwrap();
        let options = TensorOptions::new(&train_station::F64_DTYPE)
            .with_dtype(&F32_DTYPE)
            .with_device(device);
        assert_eq!(options.dtype(), &F32_DTYPE);
        assert_eq!(options.device(), Some(device));
        let leaf = Tensor::ones_with(&[2], options)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = leaf.apply(Scale(2.0)).unwrap();
        let seed = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
        let backward = BackwardOptions::new()
            .with_seed(seed.clone())
            .with_retain(true);
        assert!(backward.retain());
        assert_eq!(backward.seed().unwrap().shape(), [2]);
        output.backward_with(backward).unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [6.0, 8.0]);

        let gradients = GradientOptions::new()
            .with_seeds(vec![seed])
            .with_create_graph(false);
        assert!(!gradients.create_graph());
        assert_eq!(gradients.seeds().unwrap().len(), 1);
        let result = Tensor::gradients(&[&output], &[&leaf], gradients).unwrap();
        assert_eq!(
            result[0].as_ref().unwrap().to_vec::<f32>().unwrap(),
            [6.0, 8.0]
        );

        let convolution = ConvOptions::<2>::new()
            .with_stride([2, 3])
            .with_padding(ConvPadding::Zeros([1, 2]))
            .with_dilation([3, 4])
            .with_groups(2);
        assert_eq!(convolution.stride(), [2, 3]);
        assert_eq!(convolution.padding(), ConvPadding::Zeros([1, 2]));
        assert_eq!(convolution.dilation(), [3, 4]);
        assert_eq!(convolution.groups(), 2);
        assert!(BackwardOptions::new().seed().is_none());
        assert!(GradientOptions::new().seeds().is_none());
    });
}

#[test]
fn private_sampler_and_range_descriptors_reach_public_constructors() {
    use train_station::{Distribution, GeneratorState, IntegerRange, SliceRange};

    let runtime = ladder_runtime(&Visits::default(), false);
    runtime.enter(|| {
        let generator = GeneratorState::new(1).with_seed(7).with_counter(11);
        assert_eq!((generator.seed(), generator.counter()), (7, 11));
        assert_eq!(generator.advance(2).unwrap().counter(), 13);
        let distribution = Distribution::new(0.0, 1.0).with_loc(2.0).with_scale(0.0);
        assert_eq!((distribution.loc(), distribution.scale()), (2.0, 0.0));
        let sampled = Tensor::uniform(&[2], generator, distribution).unwrap();
        assert_eq!(sampled.to_vec::<f32>().unwrap(), [2.0, 2.0]);

        let range = IntegerRange::new(0, 1).with_low(3).with_high(4);
        assert_eq!((range.low(), range.high()), (3, 4));
        assert_eq!(
            Tensor::randint(&[2], generator, range)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [3, 3]
        );

        let values = Tensor::arange(1i64, 4, 1).unwrap();
        let slice = SliceRange::new(0, 0).with_start(1).with_end(3);
        assert_eq!((slice.start(), slice.end()), (1, 3));
        assert_eq!(
            values.slice(0, slice).unwrap().to_vec::<i64>().unwrap(),
            [2, 3]
        );
    });
}
