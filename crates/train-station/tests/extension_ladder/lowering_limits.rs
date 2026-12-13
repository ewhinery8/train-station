//! Lowering budgets count callbacks, including declines, in registered priority order.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::plan::{
    Choice, CompileLimits, CompileOptions, CompileReport, DeclineReason, Fusion, FusionBuilder,
    FusionLimits, Lowering, LoweringIdentity, LoweringSpec, Plan, Producer, Region, VariantKind,
};
use train_station::runtime::{CPU_DEVICE, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use super::{LadderProvider, SCALE, Scale, ScaleKernel, Visits, infer_same};

const REPLACEMENT: OperationIdentity = OperationIdentity {
    name: "limit_counted_scale",
    version: "1",
};

#[derive(Clone, Copy)]
struct CountedScale(f32);

impl Operation for CountedScale {
    type Attributes = f32;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &f32 {
        &self.0
    }

    fn infer(_: &f32, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        infer_same(inputs)
    }

    fn key(factor: &f32) -> Option<OperationKey> {
        Scale::key(factor)
    }
}

impl Differentiation for CountedScale {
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

struct CountingKernel(Arc<AtomicUsize>);

// SAFETY: support and execution delegate to the same ScaleKernel as the source.
unsafe impl Kernel for CountingKernel {
    type Attributes = f32;

    fn supports(&self, factor: &f32, signature: KernelSignature<'_>) -> bool {
        ScaleKernel.supports(factor, signature)
    }

    fn run(&self, factor: &f32, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        ScaleKernel.run(factor, call)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Decision {
    Match,
    Decline,
    Error,
}

struct ProbeLowering {
    decision: Decision,
    visits: Arc<AtomicUsize>,
}

// SAFETY: only a single Scale is replaced with identical inference, kernel, attributes,
// aliases, failure behavior and derivative. Other source topologies decline.
unsafe impl Lowering for ProbeLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        self.visits.fetch_add(1, Ordering::Relaxed);
        match self.decision {
            Decision::Decline => return Ok(None),
            Decision::Error => {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    "limit lowering failed",
                ));
            }
            Decision::Match => {}
        }

        let [node] = region.nodes() else {
            return Ok(None);
        };
        if node.identity() != SCALE
            || region.inputs().len() != 1
            || node.inputs().len() != 1
            || node.inputs()[0].index() != 0
            || node.outputs() != region.outputs()
        {
            return Ok(None);
        }

        let Some(&factor) = node.attributes::<f32>() else {
            return Ok(None);
        };

        let input = &region.inputs()[0];
        if input.dtype != F32_DTYPE.identity()
            || input.device != CPU_DEVICE
            || !input.layout.is_contiguous()
            || input.layout.element_stride() != 4
        {
            return Ok(None);
        }

        // SAFETY: both operations use immutable factors and the default inert discovery.
        unsafe { Plan::operation_for(runtime, CountedScale(factor), region.inputs()).map(Some) }
    }
}

#[derive(Default)]
struct LoweringCounts {
    matched: Arc<AtomicUsize>,
    declined: Arc<AtomicUsize>,
    failed: Arc<AtomicUsize>,
    unvisited: Arc<AtomicUsize>,
    replacements: Arc<AtomicUsize>,
}

fn runtime(priorities: [i32; 3], counts: &LoweringCounts) -> Runtime {
    let mut builder = Runtime::builder()
        .fusion(true)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(LadderProvider(Visits::default()))
        .unwrap();
    let provider = ProviderIdentity::of::<ProbeLowering>("1");

    builder
        .register_operation::<CountedScale>(OperationSpec {
            identity: REPLACEMENT,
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
                operation: REPLACEMENT,
                identity: KernelIdentity {
                    name: "limit_counted_scale_cpu",
                    version: "1",
                },
                priority: DEFAULT_KERNEL_PRIORITY,
                provider,
            },
            CountingKernel(Arc::clone(&counts.replacements)),
        )
        .unwrap();

    builder.register_differentiation::<CountedScale>().unwrap();

    let entries = [
        ("match", Decision::Match, &counts.matched),
        ("decline", Decision::Decline, &counts.declined),
        ("error", Decision::Error, &counts.failed),
    ];
    for ((name, decision, visits), priority) in entries.into_iter().zip(priorities) {
        builder
            .register_lowering(
                LoweringSpec {
                    identity: LoweringIdentity { name, version: "1" },
                    provider,
                    priority,
                },
                ProbeLowering {
                    decision,
                    visits: Arc::clone(visits),
                },
            )
            .unwrap();
    }

    // More registrations than the default bound must not suppress the first match.
    let versions = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
        "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
        "32", "33", "34", "35", "36", "37", "38", "39",
    ];
    for (ordinal, version) in versions.into_iter().enumerate() {
        builder
            .register_lowering(
                LoweringSpec {
                    identity: LoweringIdentity {
                        name: "limit_unvisited",
                        version,
                    },
                    provider,
                    priority: -100 - ordinal as i32,
                },
                ProbeLowering {
                    decision: Decision::Error,
                    visits: Arc::clone(&counts.unvisited),
                },
            )
            .unwrap();
    }
    builder.build().unwrap()
}

fn definition(runtime: &Runtime, limits: (usize, usize)) -> Fusion {
    let mut builder = FusionBuilder::new(
        runtime,
        FusionLimits {
            candidates: limits.0,
            rewrites: limits.1,
            ..FusionLimits::DEFAULT
        },
    );

    // A scalar has no interpreted tile variant, so a declined lowering uses the source.
    let input = builder
        .input(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(&[], 4).unwrap(),
            CPU_DEVICE,
        ))
        .unwrap();
    let output = builder.operation(Scale(2.0), &[input]).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn assert_visits(counts: &LoweringCounts, expected: [usize; 3]) {
    assert_eq!(
        [
            counts.matched.load(Ordering::Relaxed),
            counts.declined.load(Ordering::Relaxed),
            counts.failed.load(Ordering::Relaxed),
        ],
        expected
    );
    assert_eq!(counts.unvisited.load(Ordering::Relaxed), 0);
}

fn assert_result(result: Result<Vec<Tensor>, TensorError>, failed: bool) {
    if failed {
        let error = result.expect_err("visited lowering error propagates");
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(error.message(), "limit lowering failed");
    } else {
        let outputs = result.unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].to_vec::<f32>().unwrap(), [-6.0]);
    }
}

fn assert_truncation(report: &CompileReport, limits: (usize, usize)) {
    let truncated = limits.1 != 0 && limits.0 < 44;
    let truncations: Vec<_> = report
        .declined()
        .iter()
        .filter(|record| matches!(record.reason(), DeclineReason::LoweringLimit { .. }))
        .collect();

    assert_eq!(truncations.len(), usize::from(truncated));

    if truncated {
        assert_eq!(truncations[0].kind(), VariantKind::Exact);
        assert_eq!(truncations[0].workers(), 1);
        assert_eq!(
            truncations[0].reason(),
            DeclineReason::LoweringLimit {
                registered: 44,
                limit: limits.0
            }
        );
    }
}

#[test]
fn lowering_limit_counts_visits_in_priority_order() {
    let cases = [
        ([20, 10, 5], (1, 1), [1, 0, 0]),
        ([10, 20, 5], (1, 1), [0, 1, 0]),
        ([10, 5, 20], (1, 1), [0, 0, 1]),
        ([10, 5, 20], (1, 0), [0, 0, 0]),
        ([10, 5, 20], (0, 1), [0, 0, 0]),
        ([10, 20, 5], (2, 1), [1, 1, 0]),
        ([5, 20, 10], (2, 1), [0, 1, 1]),
        (
            [20, 10, 5],
            (FusionLimits::DEFAULT.candidates, 1),
            [1, 0, 0],
        ),
        ([20, 10, 5], (usize::MAX, 1), [1, 0, 0]),
    ];
    for (priorities, limits, expected) in cases {
        for exact in [false, true] {
            let counts = LoweringCounts::default();
            let runtime = runtime(priorities, &counts);
            runtime.enter(|| {
                let source = definition(&runtime, limits);
                let input = Tensor::scalar(-3.0f32).unwrap();
                let failed = expected[2] != 0;
                let matched = expected[0] != 0;
                let source_output = source.apply_unfused(&runtime, &[&input]).unwrap();
                assert_eq!(source_output[0].to_vec::<f32>().unwrap(), [-6.0]);

                if exact {
                    let compiled = runtime.compile(&source, CompileOptions::new());
                    assert_visits(&counts, expected);
                    assert_eq!(counts.replacements.load(Ordering::Relaxed), 0);
                    if failed {
                        let error = compiled.expect_err("visited error fails compilation");
                        assert_eq!(error.kind(), ErrorKind::Execution);
                        assert_eq!(error.message(), "limit lowering failed");
                        return;
                    }

                    let compiled = compiled.unwrap();
                    let report = compiled.report().unwrap();
                    assert_truncation(report, limits);
                    assert_eq!(report.variants().len(), usize::from(matched));
                    if matched {
                        assert_eq!(report.variants()[0].producer(), Producer::Lowering);
                        assert_eq!(
                            compiled.explain(&[&input]).unwrap().choice(),
                            Choice::Variant(0)
                        );
                    } else {
                        assert_eq!(
                            compiled.explain(&[&input]).unwrap().choice(),
                            Choice::Fallback
                        );
                    }
                    assert_visits(&counts, expected);
                    assert_result(compiled.apply(&[&input]), false);

                    // A compiled guard miss applies the source definition, including its
                    // own bounded lowering pass. A resident variant never consults it again.
                    let applications = if matched { 1 } else { 2 };
                    assert_visits(&counts, expected.map(|count| count * applications));
                } else {
                    assert_result(source.apply(&runtime, &[&input]), failed);
                    assert_visits(&counts, expected);
                }

                assert_eq!(
                    counts.replacements.load(Ordering::Relaxed),
                    usize::from(matched)
                );
            });
        }
    }
}

#[test]
fn lowering_truncation_respects_report_retention() {
    let counts = LoweringCounts::default();
    let runtime = runtime([20, 10, 5], &counts);
    let source = definition(&runtime, (1, 1));

    for retained in [0, 1] {
        let compiled = runtime
            .compile(
                &source,
                CompileOptions::new().limits(CompileLimits {
                    candidates: 0,
                    declined: retained,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();

        let report = compiled.report().unwrap();
        assert_eq!(report.declined().len(), retained);
        assert_eq!(report.omitted_declines(), 1 - retained);
        assert_eq!(report.variants()[0].producer(), Producer::Lowering);
        if retained != 0 {
            assert_eq!(
                report.declined()[0].reason(),
                DeclineReason::LoweringLimit {
                    registered: 44,
                    limit: 1
                }
            );
        }
    }

    assert_visits(&counts, [2, 0, 0]);
    assert_eq!(counts.replacements.load(Ordering::Relaxed), 0);
}
