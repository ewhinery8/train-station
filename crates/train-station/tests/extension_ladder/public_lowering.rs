//! Public-only replacement of exactly `ladder_scale@1(x, factor=2)`.
//!
//! This is an equivalence example, not a measured optimization. The replacement uses
//! the source arithmetic; counters distinguish bodies without changing their results.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::gradtrack::{Differentiation, SaveKind, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::{
    Choice, CompileOptions, Dimension, Fusion, Lowering, LoweringIdentity, LoweringSpec,
    MissReason, Plan, Producer, Region, Specialization,
};
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuPreparation, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, GradientOptions, Runtime, Tensor, TensorError,
};

use crate::operational::{Effect, NegatedScale, ProbeProvider, Refused};
use crate::{SCALE, Scale, ScaleKernel};

const REPLACEMENT: OperationIdentity = OperationIdentity {
    name: "ladder_public_double",
    version: "1",
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct ReplacementScale(f32);

impl Operation for ReplacementScale {
    type Attributes = f32;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &f32 {
        &self.0
    }

    fn infer(factor: &f32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Scale::infer(factor, inputs)
    }

    fn key(factor: &f32) -> Option<OperationKey> {
        Scale::key(factor)
    }
}

impl Differentiation for ReplacementScale {
    const SAVE: SaveRequirements = Scale::SAVE;
    const EDGES: SaveSet = Scale::EDGES;

    fn vjp(
        factor: &f32,
        saves: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        Scale::vjp(factor, saves, cotangents)
    }
}

#[derive(Debug)]
struct CountedKernel(Arc<AtomicUsize>);

// SAFETY: the supporting signature and complete initialization are ScaleKernel's.
// The counter is diagnostic only; no input, output or invocation pointer is retained.
unsafe impl Kernel for CountedKernel {
    type Attributes = f32;

    // Omitting tiles keeps source/replacement body counters unambiguous.
    fn supports(&self, factor: &f32, signature: KernelSignature<'_>) -> bool {
        ScaleKernel.supports(factor, signature)
    }

    fn run(&self, factor: &f32, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        ScaleKernel.run(factor, call)
    }
}

#[derive(Debug, Default)]
struct Counts {
    visits: Arc<AtomicUsize>,
    sources: Arc<AtomicUsize>,
    replacements: Arc<AtomicUsize>,
    effects: Arc<AtomicUsize>,
}

impl Counts {
    #[inline]
    fn bodies(&self) -> [usize; 2] {
        [
            self.sources.load(Ordering::Relaxed),
            self.replacements.load(Ordering::Relaxed),
        ]
    }
}

#[derive(Debug)]
struct DoubleLowering(Arc<AtomicUsize>);

// SAFETY: the boundary below admits one known pure source with one fresh escaping
// output, one input edge and no hidden operations. Identical inference, ScaleKernel
// arithmetic and derivative preserve output layout, rounding and saves. Every other
// topology or unknown semantic condition declines to ordered source execution.
unsafe impl Lowering for DoubleLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        let [node] = region.nodes() else {
            return Ok(None);
        };

        if node.identity() != SCALE
            || runtime
                .catalog()
                .operation_for::<Scale>()
                .is_none_or(|descriptor| descriptor.id() != node.operation_id())
            || region.inputs().len() != 1
            || node.inputs().len() != 1
            || node.inputs()[0].index() != 0
            || node.outputs().len() != 1
            || node.outputs() != region.outputs()
            || !region.effects().is_pure()
            || region.failure() != FailureBehavior::ContentFallible
            || region.aliases() != [OutputAlias::Fresh]
            || region.numerics() != runtime.numerics()
        {
            return Ok(None);
        }

        let Some(&factor) = node.attributes::<f32>() else {
            return Ok(None);
        };

        if factor.to_bits() != 2.0f32.to_bits() || node.key() != Scale::key(&factor).as_ref() {
            return Ok(None);
        }

        // This fixture deliberately admits zero-offset packed CPU F32 only. Offset
        // windows still have a working source kernel and exercise the layout decline.
        if region.specs().iter().any(|spec| {
            spec.dtype != F32_DTYPE.identity()
                || spec.device != CPU_DEVICE
                || !spec.layout.is_contiguous()
                || spec.layout.element_stride() != 4
                || spec.layout.byte_offset() != 0
        }) {
            return Ok(None);
        }

        // Scale saves no tensor contents. Its tracked edge retains input layout only.
        // A training contract that asks for different saves is outside this example.
        let [save] = region.saves() else {
            return Ok(None);
        };
        if save.slot != node.inputs()[0] || save.kind != SaveKind::Layout {
            return Ok(None);
        }

        // SAFETY: factor is an immutable copied scalar; default discover is inert.
        // Plan::operation_for checks the registered representation/output/kernel
        // contract and captures attributes, not invocation storage. The owning
        // Executable retains its catalog; fresh calls bind their own input/output
        // leases. There is no reassociation, FMA, alias reuse or changed failure order.
        unsafe { Plan::operation_for(runtime, ReplacementScale(factor), region.inputs()).map(Some) }
    }
}

fn runtime(counts: &Counts, fusion: bool, failure: Option<&'static str>) -> Runtime {
    let mut builder = Runtime::builder()
        .fusion(fusion)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(ProbeProvider {
            effect_runs: Arc::clone(&counts.effects),
            failing: failure,
        })
        .unwrap();

    let provider = ProviderIdentity::of::<DoubleLowering>("1");
    let spec = |identity| OperationSpec {
        identity,
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    };

    builder.register_operation::<Scale>(spec(SCALE)).unwrap();
    builder
        .register_operation::<ReplacementScale>(spec(REPLACEMENT))
        .unwrap();

    for (operation, name, runs) in [
        (SCALE, "ladder_public_source", &counts.sources),
        (
            REPLACEMENT,
            "ladder_public_replacement",
            &counts.replacements,
        ),
    ] {
        builder
            .register_kernel(
                KernelSpec {
                    operation,
                    identity: KernelIdentity { name, version: "1" },
                    priority: DEFAULT_KERNEL_PRIORITY,
                    provider,
                },
                CountedKernel(Arc::clone(runs)),
            )
            .unwrap();
    }

    builder.register_differentiation::<Scale>().unwrap();
    builder
        .register_differentiation::<ReplacementScale>()
        .unwrap();
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "ladder_public_double",
                    version: "1",
                },
                provider,
                priority: 100,
            },
            DoubleLowering(Arc::clone(&counts.visits)),
        )
        .unwrap();

    builder.build().unwrap()
}

fn definition(
    runtime: &Runtime,
    operation: impl Operation<Output = Tensor> + Clone + Send + Sync,
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let input = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();
    let output = builder.operation(operation, &[input]).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn exact(input: &Tensor) -> CompileOptions {
    CompileOptions::new().specialize(Specialization::Exact(Box::new([TensorSpec::new(
        input.dtype().identity(),
        input.layout().clone(),
        input.device().identity(),
    )])))
}

fn values(outputs: Result<Vec<Tensor>, TensorError>) -> Vec<f32> {
    let outputs = outputs.unwrap();
    assert_eq!(outputs.len(), 1);
    outputs[0].to_vec::<f32>().unwrap()
}

fn check_equivalence(fusion: bool) {
    let counts = Counts::default();
    let runtime = runtime(&counts, fusion, None);
    runtime.enter(|| {
        let source = definition(&runtime, Scale(2.0));
        let input = Tensor::from_iter([-3.0f32, -0.0, 1.5, 4.0], &[4]).unwrap();
        let expected = values(source.apply_unfused(&runtime, &[&input]));
        assert_eq!(counts.bodies(), [1, 0]);
        assert_eq!(values(source.apply(&runtime, &[&input])), expected);
        assert_eq!(counts.bodies(), if fusion { [1, 1] } else { [2, 0] });

        let compiled = runtime.compile(&source, exact(&input)).unwrap();
        assert_eq!(counts.bodies(), if fusion { [1, 1] } else { [2, 0] });

        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), usize::from(fusion));

        if fusion {
            assert_eq!(report.variants()[0].producer(), Producer::Lowering);
            assert_eq!(
                compiled.explain(&[&input]).unwrap().choice(),
                Choice::Variant(0)
            );
        }

        assert_eq!(values(compiled.apply(&[&input])), expected);
        assert_eq!(counts.bodies(), if fusion { [1, 2] } else { [3, 0] });
        assert_eq!(
            counts.visits.load(Ordering::Relaxed),
            if fusion { 2 } else { 0 }
        );

        // Ordinary tracked extensions expand the source even when an untracked exact
        // replacement exists. Nonunit seeds verify the declared derivative contract.
        let leaf = input.requires_grad(true).unwrap();
        assert_eq!(
            compiled.explain(&[&leaf]).unwrap().choice(),
            Choice::TrackedExpansion
        );
        let seeds = Tensor::from_iter([0.25f32, -2.0, 3.0, -0.5], &[4]).unwrap();

        for output in [
            source.apply_unfused(&runtime, &[&leaf]).unwrap().remove(0),
            source.apply(&runtime, &[&leaf]).unwrap().remove(0),
            compiled.apply(&[&leaf]).unwrap().remove(0),
            leaf.apply(ReplacementScale(2.0)).unwrap(),
        ] {
            assert_eq!(output.to_vec::<f32>().unwrap(), expected);

            let gradient = Tensor::gradients(
                &[&output],
                &[&leaf],
                GradientOptions::new()
                    .with_seeds(vec![seeds.clone()])
                    .with_create_graph(false),
            )
            .unwrap()
            .remove(0)
            .unwrap();

            assert_eq!(gradient.to_vec::<f32>().unwrap(), [0.5, -4.0, 6.0, -1.0]);
        }

        assert_eq!(counts.bodies(), if fusion { [4, 3] } else { [6, 1] });
        assert_eq!(
            counts.visits.load(Ordering::Relaxed),
            if fusion { 2 } else { 0 }
        );
    });
}

fn check_declines() {
    let counts = Counts::default();
    let runtime = runtime(&counts, true, None);
    runtime.enter(|| {
        let input = Tensor::from_iter([-3.0f32, -2.0, -1.0, 0.0], &[4]).unwrap();
        let changed = definition(&runtime, Scale(3.0));
        assert_eq!(
            values(changed.apply(&runtime, &[&input])),
            [-9.0, -6.0, -3.0, 0.0]
        );

        let compiled = runtime.compile(&changed, exact(&input)).unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());
        assert_eq!(values(compiled.apply(&[&input])), [-9.0, -6.0, -3.0, 0.0]);
        assert_eq!(counts.bodies(), [2, 0]);
        assert_eq!(counts.visits.load(Ordering::Relaxed), 3);

        // Same name and canonical factor bytes, a different version and arithmetic.
        let other_version = definition(&runtime, NegatedScale(2.0));
        assert_eq!(
            values(other_version.apply(&runtime, &[&input])),
            [6.0, 4.0, 2.0, -0.0]
        );
        let compiled = runtime.compile(&other_version, exact(&input)).unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());
        assert_eq!(values(compiled.apply(&[&input])), [6.0, 4.0, 2.0, -0.0]);
        assert_eq!(counts.bodies(), [2, 0]);
        assert_eq!(counts.visits.load(Ordering::Relaxed), 6);

        let source = definition(&runtime, Scale(2.0));
        let compiled = runtime.compile(&source, exact(&input)).unwrap();
        let offset = Tensor::from_iter([99.0f32, -3.0, -2.0, -1.0, 0.0], &[5])
            .unwrap()
            .narrow(0, 1, 4)
            .unwrap();

        assert!(offset.layout().byte_offset() != 0);
        let miss = compiled.explain(&[&offset]).unwrap();
        assert_eq!(miss.choice(), Choice::Fallback);
        assert_eq!(miss.miss(), Some(MissReason::Layout));
        assert_eq!(
            values(source.apply_unfused(&runtime, &[&offset])),
            [-6.0, -4.0, -2.0, 0.0]
        );
        assert_eq!(
            values(source.apply(&runtime, &[&offset])),
            [-6.0, -4.0, -2.0, 0.0]
        );
        assert_eq!(values(compiled.apply(&[&offset])), [-6.0, -4.0, -2.0, 0.0]);
        assert_eq!(counts.bodies(), [5, 0]);
        assert_eq!(counts.visits.load(Ordering::Relaxed), 9);

        assert_eq!(values(compiled.apply(&[&input])), [-6.0, -4.0, -2.0, 0.0]);
        assert_eq!(counts.bodies(), [5, 1]);

        runtime
            .reconfigure_cpu_execution(
                &CpuExecutionOptions::new().with_preparation(CpuPreparation::Disabled),
            )
            .unwrap();

        let miss = compiled.explain(&[&input]).unwrap();
        assert_eq!(miss.choice(), Choice::Fallback);
        assert_eq!(miss.miss(), Some(MissReason::Stale));
        assert_eq!(values(compiled.apply(&[&input])), [-6.0, -4.0, -2.0, 0.0]);
        assert_eq!(counts.visits.load(Ordering::Relaxed), 10);

        let fresh = runtime.compile(&source, exact(&input)).unwrap();
        assert!(!Arc::ptr_eq(&compiled, &fresh));
        assert_eq!(
            fresh.explain(&[&input]).unwrap().choice(),
            Choice::Variant(0)
        );

        let fresh_input = Tensor::from_iter([5.0f32, 6.0, 7.0, 8.0], &[4]).unwrap();
        assert_eq!(
            values(fresh.apply(&[&fresh_input])),
            [10.0, 12.0, 14.0, 16.0]
        );
        assert_eq!(counts.bodies(), [5, 3]);
        assert_eq!(counts.visits.load(Ordering::Relaxed), 11);
    });
}

fn check_unreturned_effects(fusion: bool, failure: Option<&'static str>) {
    let counts = Counts::default();
    let runtime = runtime(&counts, fusion, failure);
    runtime.enter(|| {
        let input = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input(TensorSpec::new(
                F32_DTYPE.identity(),
                input.layout().clone(),
                CPU_DEVICE,
            ))
            .unwrap();

        builder.operation(Effect(1.0), &[slot]).unwrap();
        let output = builder.operation(Scale(2.0), &[slot]).unwrap()[0];
        builder.operation(Effect(3.0), &[slot]).unwrap();
        let source = builder.finish(&[output]).unwrap();

        let compiled = runtime.compile(&source, CompileOptions::new()).unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());
        assert_eq!(counts.effects.load(Ordering::Relaxed), 0);
        assert_eq!(counts.bodies(), [0, 0]);

        for application in 1..=3 {
            let result = match application {
                1 => source.apply_unfused(&runtime, &[&input]),
                2 => source.apply(&runtime, &[&input]),
                _ => compiled.apply(&[&input]),
            };

            if let Some(message) = failure {
                let error = result.expect_err("first unreturned effect fails before scale");
                assert_eq!(error.kind(), ErrorKind::Execution);
                assert_eq!(
                    error.message(),
                    format!("ladder_effect(): {message}; input 0: shape [4], dtype f32")
                );
            } else {
                assert_eq!(values(result), [2.0, 4.0, 6.0, 8.0]);
            }

            assert_eq!(
                counts.effects.load(Ordering::Relaxed),
                application * if failure.is_some() { 1 } else { 2 }
            );
        }

        assert_eq!(
            counts.effects.load(Ordering::Relaxed),
            if failure.is_some() { 3 } else { 6 }
        );
        assert_eq!(
            counts.bodies(),
            if failure.is_some() { [0, 0] } else { [3, 0] }
        );
        assert_eq!(counts.visits.load(Ordering::Relaxed), 0);
    });
}

fn check_unreturned_failure() {
    let counts = Counts::default();
    let runtime = runtime(&counts, true, None);
    runtime.enter(|| {
        let input = Tensor::scalar(3.0f32).unwrap();
        let mut builder = Fusion::builder(&runtime);
        let slot = builder
            .input(TensorSpec::new(
                F32_DTYPE.identity(),
                input.layout().clone(),
                CPU_DEVICE,
            ))
            .unwrap();

        builder.operation(Refused(1.0), &[slot]).unwrap();
        let output = builder.operation(Scale(2.0), &[slot]).unwrap()[0];
        let source = builder.finish(&[output]).unwrap();

        let expected = source.apply_unfused(&runtime, &[&input]).unwrap_err();
        let compiled = runtime.compile(&source, CompileOptions::new()).unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());

        for result in [source.apply(&runtime, &[&input]), compiled.apply(&[&input])] {
            let error = result.expect_err("unreturned source failure must not disappear");
            assert_eq!(error.kind(), expected.kind());
            assert_eq!(error.message(), expected.message());
        }

        assert_eq!(counts.visits.load(Ordering::Relaxed), 3);
        assert_eq!(counts.bodies(), [0, 0]);
    });
}

#[test]
fn public_lowering_replaces_only_equivalent_sources() {
    for fusion in [false, true] {
        check_equivalence(fusion);
        check_unreturned_effects(fusion, None);
        check_unreturned_effects(fusion, Some("public lowering first failure"));
    }
    check_declines();
    check_unreturned_failure();
}
