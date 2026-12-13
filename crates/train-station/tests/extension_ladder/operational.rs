//! Operational acceptance of the extension ladder through the public surface only:
//! version identity, reconfiguration epochs, effects, kernel refusal and failure with no
//! built-in substitution, failed initialization, lifetime and independent derivatives.

use train_station::runtime::{CpuExecutionOptions, CpuPreparation};

use super::*;

const NEGATED: OperationIdentity = OperationIdentity {
    name: "ladder_scale",
    version: "2",
};
const EFFECT: OperationIdentity = OperationIdentity {
    name: "ladder_effect",
    version: "1",
};
const REFUSED: OperationIdentity = OperationIdentity {
    name: "ladder_refused",
    version: "1",
};

/// Same canonical key bytes as [`Scale`], a different registered version and semantics.
#[derive(Clone, Copy)]
pub(super) struct NegatedScale(pub(super) f32);

/// A host-callback effect: its kernel counts every execution.
#[derive(Clone, Copy)]
pub(super) struct Effect(pub(super) f32);

/// Registered with a kernel that supports nothing and has no other implementation.
#[derive(Clone, Copy)]
pub(super) struct Refused(pub(super) f32);

macro_rules! keyed_scale_operation {
    ($operation:ty) => {
        impl Operation for $operation {
            type Attributes = f32;
            type Output = Tensor;

            fn attributes(&self) -> &f32 {
                &self.0
            }

            fn infer(
                _: &f32,
                inputs: &[TensorSpec<&Layout>],
            ) -> Result<InferredOutputs, TensorError> {
                infer_same(inputs)
            }

            fn key(factor: &f32) -> Option<OperationKey> {
                Some(OperationKey::new(factor.to_bits().to_le_bytes()))
            }
        }
    };
}

keyed_scale_operation!(NegatedScale);
keyed_scale_operation!(Effect);
keyed_scale_operation!(Refused);

/// Writes `sign * factor * x`, counts executions and optionally fails after counting.
struct ProbeKernel {
    sign: f32,
    runs: Arc<AtomicUsize>,
    failure: Option<&'static str>,
    supported: bool,
}

// SAFETY: `supports` admits only packed native F32 of equal shape; every output element is
// written once from the matching input element and nothing is retained.
unsafe impl Kernel for ProbeKernel {
    type Attributes = f32;

    const TILE: Option<TileImplementation<f32>> = None;

    fn supports(&self, _: &f32, signature: KernelSignature<'_>) -> bool {
        self.supported && is_packed_f32(signature)
    }

    fn run(&self, factor: &f32, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.runs.fetch_add(1, Ordering::Relaxed);
        if let Some(message) = self.failure {
            return Err(TensorError::new(ErrorKind::Execution, message));
        }

        let source = call.inputs()[0];
        for index in 0..source.spec().layout.numel() {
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
                    .write(self.sign * *factor * value);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

fn spec(identity: OperationIdentity, effects: EffectSet) -> OperationSpec {
    OperationSpec {
        identity,
        domain: OperationDomain::ANY,
        effects,
        failure: FailureBehavior::ContentFallible,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    }
}

fn register_probe<O: Operation>(
    builder: &mut RuntimeBuilder,
    operation: OperationSpec,
    kernel: ProbeKernel,
) -> Result<(), TensorError> {
    let provider = ProviderIdentity::of::<ProbeKernel>("1");
    builder.register_operation::<O>(operation)?;

    builder.register_kernel(
        KernelSpec {
            operation: operation.identity,
            identity: KernelIdentity {
                name: "ladder_probe_cpu",
                version: "1",
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider,
        },
        kernel,
    )
}

/// Registers the negated version, the counting effect, the refusing operation and a failing
/// twin of the effect, each with its own counter.
pub(super) struct ProbeProvider {
    pub(super) effect_runs: Arc<AtomicUsize>,
    pub(super) failing: Option<&'static str>,
}

impl Provider for ProbeProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let kernel = |sign, runs: &Arc<AtomicUsize>, failure, supported| ProbeKernel {
            sign,
            runs: Arc::clone(runs),
            failure,
            supported,
        };

        let unused = Arc::new(AtomicUsize::new(0));
        register_probe::<NegatedScale>(
            builder,
            spec(NEGATED, EffectSet::PURE),
            kernel(-1.0, &unused, None, true),
        )?;
        register_probe::<Effect>(
            builder,
            spec(EFFECT, EffectSet::HOST_CALLBACK),
            kernel(1.0, &self.effect_runs, self.failing, true),
        )?;
        register_probe::<Refused>(
            builder,
            spec(REFUSED, EffectSet::PURE),
            kernel(1.0, &unused, None, false),
        )
    }
}

fn probe_runtime(effect_runs: &Arc<AtomicUsize>, failing: Option<&'static str>) -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin provider")
        .install(LadderProvider(Visits::default()))
        .expect("ladder provider")
        .install(ProbeProvider {
            effect_runs: Arc::clone(effect_runs),
            failing,
        })
        .expect("probe provider")
        .build()
        .expect("freeze catalog")
}

fn read(result: Result<Tensor, TensorError>) -> Result<Vec<f32>, TensorError> {
    result.and_then(|tensor| tensor.to_vec::<f32>())
}

#[test]
fn operation_versions_and_attributes_never_share_a_compiled_artifact() {
    let runtime = probe_runtime(&Arc::new(AtomicUsize::new(0)), None);
    runtime.enter(|| {
        let compile = |definition: Fusion| runtime.compile(&definition, CompileOptions::new());
        let first = compile(scaled_sum(&runtime, Scale(2.0))).unwrap();
        let again = compile(scaled_sum(&runtime, Scale(2.0))).unwrap();
        let other_factor = compile(scaled_sum(&runtime, Scale(3.0))).unwrap();
        let other_version = compile(scaled_sum(&runtime, NegatedScale(2.0))).unwrap();

        assert!(Arc::ptr_eq(&first, &again), "equal compilations are shared");
        assert!(!Arc::ptr_eq(&first, &other_factor));
        assert!(
            !Arc::ptr_eq(&first, &other_version),
            "identical key bytes under another version must not alias"
        );

        for length in [8, 4096] {
            let (x, y) = (ramp(length), ramp(length));
            let apply = |artifact: &Arc<_>| -> Vec<f32> {
                let artifact: &Arc<train_station::plan::Executable> = artifact;
                artifact.apply(&[&x, &y]).unwrap()[0].to_vec().unwrap()
            };
            let expected = |sign: f32, factor: f32| -> Vec<f32> {
                (0..length)
                    .map(|index| {
                        let value = index as f32 - 3.0;
                        sign * factor * value + value
                    })
                    .collect()
            };

            assert_eq!(apply(&first), expected(1.0, 2.0), "{length}");
            assert_eq!(apply(&other_factor), expected(1.0, 3.0), "{length}");
            assert_eq!(apply(&other_version), expected(-1.0, 2.0), "{length}");
        }
    });
}

#[test]
fn reconfiguration_starts_a_new_epoch_and_a_held_artifact_keeps_its_results() {
    let runtime = probe_runtime(&Arc::new(AtomicUsize::new(0)), None);
    let definition = scaled_sum(&runtime, Scale(2.0));
    let held = runtime.compile(&definition, CompileOptions::new()).unwrap();
    let (x, y) = runtime.enter(|| (ramp(4096), ramp(4096)));
    let before = held.apply(&[&x, &y]).unwrap()[0].to_vec::<f32>().unwrap();

    runtime
        .reconfigure_cpu_execution(
            &CpuExecutionOptions::new().with_preparation(CpuPreparation::Disabled),
        )
        .unwrap();

    let fresh = runtime.compile(&definition, CompileOptions::new()).unwrap();
    assert!(
        !Arc::ptr_eq(&held, &fresh),
        "a plan compiled under another preparation permission is not reused"
    );
    for artifact in [&held, &fresh] {
        let after = artifact.apply(&[&x, &y]).unwrap()[0]
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(after, before);
    }
}

#[test]
fn an_effect_runs_once_per_execution_and_never_at_compile_time() {
    let runs = Arc::new(AtomicUsize::new(0));
    let runtime = probe_runtime(&runs, None);
    runtime.enter(|| {
        let compiled = runtime
            .compile(&scaled_sum(&runtime, Effect(2.0)), CompileOptions::new())
            .unwrap();
        assert_eq!(runs.load(Ordering::Relaxed), 0, "compile is metadata only");

        for (applications, length) in [(1, 8), (2, 4096), (3, 8)] {
            runs.store(0, Ordering::Relaxed);
            for _ in 0..applications {
                let (x, y) = (ramp(length), ramp(length));
                let output = compiled.apply(&[&x, &y]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap();
                let expected: Vec<f32> = (0..length).map(|i| (i as f32 - 3.0) * 3.0).collect();
                assert_eq!(output, expected);
            }
            assert_eq!(runs.load(Ordering::Relaxed), applications, "{length}");
        }

        runs.store(0, Ordering::Relaxed);
        let eager = read(Ok(ramp(64).apply(Effect(0.5)).unwrap())).unwrap();
        assert_eq!(eager[0], -1.5);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    });
}

#[test]
fn refusal_and_failure_reach_the_caller_with_no_builtin_substitution() {
    let runs = Arc::new(AtomicUsize::new(0));
    let failing = probe_runtime(&runs, Some("probe kernel failed"));
    failing.enter(|| {
        let error = read(ramp(64).apply(Effect(2.0))).expect_err("kernel failure");
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(runs.load(Ordering::Relaxed) >= 1);

        let compiled = failing
            .compile(&scaled_sum(&failing, Effect(2.0)), CompileOptions::new())
            .unwrap();
        for length in [8, 4096] {
            let (x, y) = (ramp(length), ramp(length));
            let result = compiled
                .apply(&[&x, &y])
                .and_then(|outputs| outputs[0].to_vec::<f32>());
            assert_eq!(result.expect_err("fails").kind(), ErrorKind::Execution);
        }

        // The runtime stays usable: a healthy operation still computes exactly.
        let healthy = read(ramp(64).apply(Scale(2.0))).unwrap();
        assert_eq!(healthy[3], 0.0);
        assert_eq!(healthy[10], 14.0);
    });

    // A kernel that refuses every signature leaves the operation without an implementation:
    // there is no CPU or built-in fallback for an extension operation.
    let runtime = probe_runtime(&Arc::new(AtomicUsize::new(0)), None);
    runtime.enter(|| {
        let error = read(ramp(64).apply(Refused(2.0))).expect_err("no supporting kernel");
        assert!(matches!(
            error.kind(),
            ErrorKind::Catalog | ErrorKind::Execution
        ));

        // Another dtype is outside the supporting kernel's signature as well.
        let wide = Tensor::from_iter((0..16).map(f64::from), &[16]).unwrap();
        assert!(read(wide.apply(Scale(2.0))).is_err());
    });
}

#[test]
fn failed_initialization_registers_nothing_and_consults_no_rung() {
    struct IncompleteProvider(Visits);
    impl Provider for IncompleteProvider {
        fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
            let provider = ProviderIdentity::of::<Self>("1");
            builder.register_operation::<Scale>(spec(SCALE, EffectSet::PURE))?;
            builder.register_generator(
                GeneratorSpec {
                    identity: GeneratorIdentity {
                        name: "incomplete_generator",
                        version: "1",
                    },
                    provider,
                    priority: 1,
                },
                DecliningGenerator(self.0.clone()),
            )?;
            // A kernel for an operation nobody registered cannot be frozen.
            builder.register_kernel(
                KernelSpec {
                    operation: REFUSED,
                    identity: KernelIdentity {
                        name: "orphan",
                        version: "1",
                    },
                    priority: DEFAULT_KERNEL_PRIORITY,
                    provider,
                },
                ScaleKernel,
            )
        }
    }

    let visits = Visits::default();
    let failed = Runtime::builder()
        .install(BuiltinCpuProvider)
        .and_then(|builder| builder.install(IncompleteProvider(visits.clone())))
        .and_then(RuntimeBuilder::build);
    assert_eq!(
        failed.err().expect("orphan kernel").kind(),
        ErrorKind::Catalog
    );
    assert_eq!(visits.generators.load(Ordering::Relaxed), 0);
    assert_eq!(visits.lowerings.load(Ordering::Relaxed), 0);

    // Installing the same provider twice is a duplicate identity, not a silent second copy.
    let twice = Runtime::builder()
        .install(LadderProvider(Visits::default()))
        .and_then(|builder| builder.install(LadderProvider(Visits::default())));
    let Err(duplicate) = twice else {
        panic!("a second install of one provider must fail");
    };
    assert_eq!(duplicate.kind(), ErrorKind::Catalog);

    // A later runtime is unaffected by either failure.
    let runtime = ladder_runtime(&Visits::default(), true);
    runtime.enter(|| {
        let output = read(ramp(16).apply(Scale(2.0))).unwrap();
        assert_eq!(output[4], 2.0);
    });
}

#[test]
fn compiled_artifacts_outlive_their_definition_and_release_provider_state() {
    let visits = Visits::default();
    let runtime = ladder_runtime(&visits, true);
    let compiled = {
        let definition = scaled_sum(&runtime, Scale(2.0));
        runtime.compile(&definition, CompileOptions::new()).unwrap()
    };
    assert!(
        Arc::strong_count(&visits.generators) > 1,
        "providers are retained"
    );

    let (x, y) = runtime.enter(|| (ramp(4096), ramp(4096)));
    let kept = compiled.apply(&[&x, &y]).unwrap();

    drop(runtime);
    let expected: Vec<f32> = (0..4096).map(|i| (i as f32 - 3.0) * 3.0).collect();
    assert_eq!(kept[0].to_vec::<f32>().unwrap(), expected);
    assert_eq!(
        compiled.apply(&[&x, &y]).unwrap()[0]
            .to_vec::<f32>()
            .unwrap(),
        expected,
        "the artifact keeps its catalog after the last runtime handle drops"
    );

    // Inputs of another catalog are refused, not silently executed.
    let foreign = ramp(4096);
    let refusal = compiled
        .apply(&[&foreign, &foreign])
        .expect_err("foreign inputs");
    assert_eq!(refusal.kind(), ErrorKind::Catalog);

    drop((compiled, kept, x, y));
    assert_eq!(
        Arc::strong_count(&visits.generators),
        1,
        "the catalog, and with it every provider callback, is released"
    );
}

#[test]
fn chained_extension_derivatives_match_the_independent_expectation() {
    for fusion in [false, true] {
        let runtime = ladder_runtime(&Visits::default(), fusion);
        runtime.enter(|| {
            let length = 2048;
            let leaf = ramp(length).requires_grad(true).unwrap();
            let weights =
                Tensor::from_iter((0..length).map(|i| (i % 7) as f32 - 3.0), &[length]).unwrap();

            // loss = sum(w * (-0.5 * (2.5 * x) + x)); d loss / dx = w * (1 - 1.25).
            let chain = leaf.apply(Scale(2.5)).unwrap().apply(Scale(-0.5)).unwrap();
            let total = chain
                .add(&leaf)
                .unwrap()
                .mul(&weights)
                .unwrap()
                .sum()
                .unwrap();

            total.backward().unwrap();

            let expected: Vec<f32> = (0..length)
                .map(|i| ((i % 7) as f32 - 3.0) * -0.25)
                .collect();
            assert_eq!(
                leaf.grad().unwrap().to_vec::<f32>().unwrap(),
                expected,
                "fusion {fusion}"
            );
        });
    }
}
