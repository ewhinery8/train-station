//! Exact replay distinguishes complete tuples and fails before incompatible bodies run.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use train_station::kernel::{
    CandidateAdmission, ConfigurationIdentity, ConfigurationMode, ConfigurationParameters,
    ConfigurationParts, ConfigurationQuery, ConfigurationSet, DispatchMode, IsaLane, Kernel,
    KernelCall, KernelConfiguration, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
    PackingChoice, PartitionMode, ResourceRequirements, SelectedPath, TailStrategy, Traversal,
    WorkFacts,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, OperationDomain, OperationSpec, OutputAlias,
};
use train_station::runtime::{CpuExecutionOptions, CpuExecutor, CpuFeatures, ProviderIdentity};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

use crate::parallel_support::{MARK, Mark, MarkKernel, isolate_quiet_process};

const KERNEL: KernelIdentity = KernelIdentity {
    name: "exact_mark",
    version: "1.0.0",
};

fn parts(block: u16, workers: u32) -> ConfigurationParts {
    ConfigurationParts {
        identity: ConfigurationIdentity::new("same-name", "1.0.0"),
        resources: ResourceRequirements::new(workers),
        isa: IsaLane::Scalar,
        tail: if workers == 1 {
            TailStrategy::ScalarCleanup
        } else {
            TailStrategy::SmallerEdgeTile
        },
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tiles: (4, 8, block),
        mr: 2,
        nr: 4,
        partition: PartitionMode::Static,
        // Synthetic costs make automatic selection prefer the two-worker seed.
        work: WorkFacts::analytical(
            (
                u64::from(64 - block) * if workers == 1 { 1024 } else { 1 },
                64,
                64,
                64,
            ),
            (4, 1, 1),
            false,
        ),
    }
}

fn configuration(block: u16, workers: u32) -> KernelConfiguration {
    KernelConfiguration::try_new(parts(block, workers)).unwrap()
}

#[derive(Debug, Default)]
struct Observed {
    calls: AtomicUsize,
    // Each runtime executes at most twice; retain both immutable observations.
    parameters: [OnceLock<ConfigurationParameters>; 2],
}

#[derive(Debug)]
struct ReplayKernel {
    observed: Arc<Observed>,
}

// SAFETY: MarkKernel establishes the F32 output domain and initializes every output.
// This probe only observes schedule metadata; no ISA-specific instructions are issued.
unsafe impl Kernel for ReplayKernel {
    type Attributes = ();

    fn supports(&self, attributes: &(), signature: KernelSignature<'_>) -> bool {
        MarkKernel.supports(attributes, signature)
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let mut set = ConfigurationSet::EMPTY;

        // A changed input layout removes these schedules even though the kernel
        // still supports the operation, so exact replay must report a tuple miss.
        if !query.signature().inputs[0].layout.is_contiguous() {
            return set;
        }

        let blocks: &[u16] = match query.mode() {
            ConfigurationMode::Seed => &[8, 16],
            ConfigurationMode::Propose { page: 0 } => &[8, 16, 32],
            ConfigurationMode::Propose { .. } => &[],
        };

        for &block in blocks {
            for workers in [1, 2] {
                if workers <= query.worker_limit() {
                    assert_eq!(
                        set.push(configuration(block, workers)),
                        CandidateAdmission::Admitted
                    );
                }
            }
        }

        set
    }

    fn run(&self, attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let index = self.observed.calls.fetch_add(1, Ordering::Relaxed);
        self.observed.parameters[index]
            .set(call.configuration().unwrap().parameters())
            .unwrap();

        MarkKernel.run(attributes, call)
    }
}

fn runtime(mode: DispatchMode, workers: u32) -> (Runtime, Arc<Observed>) {
    let observed = Arc::new(Observed::default());
    let options = CpuExecutionOptions::new().with_max_workers(workers);
    let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
    let mut builder = Runtime::builder()
        .fusion(false)
        .dispatch_trace_limit(16)
        .cpu_executor(executor)
        .cpu_execution(options)
        .cpu_features(CpuFeatures::NONE)
        .dispatch_mode(mode)
        .install(BuiltinCpuProvider)
        .unwrap();

    builder
        .register_operation::<Mark>(OperationSpec {
            identity: MARK,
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
                operation: MARK,
                identity: KERNEL,
                priority: 1,
                provider: ProviderIdentity::of::<ReplayKernel>("1.0.0"),
            },
            ReplayKernel {
                observed: Arc::clone(&observed),
            },
        )
        .unwrap();

    // A lower-priority same-name registration makes unqualified forcing ambiguous.
    // Exact replay must retain the provider reported by the original invocation.
    builder
        .register_kernel(
            KernelSpec {
                operation: MARK,
                identity: KERNEL,
                priority: 0,
                provider: ProviderIdentity::of::<MarkKernel>("1.0.0"),
            },
            ReplayKernel {
                observed: Arc::new(Observed::default()),
            },
        )
        .unwrap();

    (builder.build().unwrap(), observed)
}

fn force(parameters: ConfigurationParameters) -> DispatchMode {
    DispatchMode::force_exact(
        (KERNEL.name, KERNEL.version),
        ProviderIdentity::of::<ReplayKernel>("1.0.0"),
        parameters,
    )
}

fn run(runtime: &Runtime, transposed: bool) -> Result<Vec<f32>, TensorError> {
    runtime.enter(|| {
        let input = Tensor::from_slice(&[0.0f32; 8])?.reshape(&[2, 4])?;
        let input = if transposed {
            input.transpose(0, 1)?
        } else {
            input
        };

        input.apply(Mark)?.to_vec::<f32>()
    })
}

fn reported(runtime: &Runtime, observed: &Observed) -> SelectedPath {
    let path = *runtime.selected_paths().last().unwrap();
    let index = observed.calls.load(Ordering::Relaxed) - 1;
    assert_eq!(Some(&path.parameters()), observed.parameters[index].get());
    assert_eq!(
        path.provider(),
        Some(ProviderIdentity::of::<ReplayKernel>("1.0.0"))
    );

    path
}

fn miss((runtime, observed): (&Runtime, &Observed), transposed: bool, message: &str) {
    let error = run(runtime, transposed).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert!(error.message().contains(message), "{error}");
    assert_eq!(observed.calls.load(Ordering::Relaxed), 0);
    assert!(runtime.selected_paths().is_empty());
}

#[test]
fn exact_replay_binds_reported_parameters() {
    if isolate_quiet_process(
        "TS_EXACT_REPLAY",
        "exact_replay::exact_replay_binds_reported_parameters",
    ) {
        return;
    }

    let (automatic, observed) = runtime(DispatchMode::automatic(), 2);
    assert_eq!(run(&automatic, false).unwrap(), [2.0; 8]);
    assert_eq!(
        reported(&automatic, &observed).parameters(),
        configuration(16, 2).parameters()
    );

    automatic.cpu_executor().set_capacity(1).unwrap();
    assert_eq!(run(&automatic, false).unwrap(), [1.0; 8]);
    let path = reported(&automatic, &observed);
    assert_eq!(path.parameters(), configuration(8, 1).parameters());

    let (replay, observed) = runtime(force(path.parameters()), 2);
    assert_eq!(run(&replay, false).unwrap(), [1.0; 8]);
    assert_eq!(reported(&replay, &observed).parameters(), path.parameters());

    // Same name and team: each K block must reach the body unchanged. Block 32
    // exists only on a proposal page, including when replaying its own report.
    for block in [8, 16, 32] {
        let parameters = configuration(block, 1).parameters();
        let (exact, observed) = runtime(force(parameters), 2);
        assert_eq!(run(&exact, false).unwrap(), [1.0; 8]);
        let path = reported(&exact, &observed);
        assert_eq!(path.parameters(), parameters);

        let (replay, observed) = runtime(
            DispatchMode::force_exact(
                (path.name, path.version),
                path.provider().unwrap(),
                path.parameters(),
            ),
            2,
        );
        assert_eq!(run(&replay, false).unwrap(), [1.0; 8]);
        assert_eq!(reported(&replay, &observed).parameters(), parameters);
    }

    let (team, observed) = runtime(force(configuration(32, 2).parameters()), 2);
    assert_eq!(run(&team, false).unwrap(), [2.0; 8]);
    assert_eq!(
        reported(&team, &observed).parameters(),
        configuration(32, 2).parameters()
    );
}

#[test]
fn exact_replay_rejects_incompatible_contexts() {
    if isolate_quiet_process(
        "TS_EXACT_CONTEXTS",
        "exact_replay::exact_replay_rejects_incompatible_contexts",
    ) {
        return;
    }

    let (narrowed, observed) = runtime(force(configuration(32, 2).parameters()), 2);
    narrowed.cpu_executor().set_capacity(1).unwrap();
    miss(
        (&narrowed, &observed),
        false,
        "exact configuration does not fit the grant",
    );

    let (limited, observed) = runtime(force(configuration(32, 2).parameters()), 1);
    miss(
        (&limited, &observed),
        false,
        "exact configuration exceeds the worker limit",
    );

    let (layout, observed) = runtime(force(configuration(32, 1).parameters()), 2);
    miss(
        (&layout, &observed),
        true,
        "exact configuration is ineligible for the current signature",
    );

    let (wrong_provider, observed) = runtime(
        force(configuration(32, 1).parameters())
            .require_provider(ProviderIdentity::of::<u8>("1.0.0")),
        2,
    );
    miss(
        (&wrong_provider, &observed),
        false,
        "forced kernel is not registered",
    );

    let (wrong_version, observed) = runtime(
        force(configuration(32, 1).parameters()).require_configuration_version("other"),
        2,
    );
    miss(
        (&wrong_version, &observed),
        false,
        "exact configuration identity mismatch",
    );

    for isa in [IsaLane::Sse, IsaLane::Avx2, IsaLane::Avx512] {
        let mut masked = parts(32, 1);
        masked.isa = isa;
        let width = isa.lanes(4) as u16;
        masked.work = WorkFacts::analytical((8, 64, 64, 64), (4, width, width), false);

        let (runtime, observed) = runtime(
            force(KernelConfiguration::try_new(masked).unwrap().parameters()),
            2,
        );
        miss(
            (&runtime, &observed),
            false,
            "exact configuration ISA is ineligible",
        );
    }
}

#[test]
fn exact_replay_rejects_each_changed_parameter() {
    if isolate_quiet_process(
        "TS_EXACT_PARAMETERS",
        "exact_replay::exact_replay_rejects_each_changed_parameter",
    ) {
        return;
    }

    let mut changed = [parts(32, 1); 11];
    changed[0].identity = ConfigurationIdentity::new("other-name", "1.0.0");
    changed[1].identity = ConfigurationIdentity::new("same-name", "other-version");
    changed[2].tail = TailStrategy::SmallerEdgeTile;
    changed[3].packing = PackingChoice::PrivatePanel;
    changed[4].traversal = Traversal::MatmulMnk;
    changed[5].partition = PartitionMode::Dynamic;
    changed[6].tiles.0 += 1;
    changed[7].tiles.1 += 1;
    changed[8].tiles.2 += 1;
    changed[9].mr += 1;
    changed[10].nr += 1;

    for parts in changed {
        let parameters = KernelConfiguration::try_new(parts).unwrap().parameters();
        let (runtime, observed) = runtime(force(parameters), 2);
        miss(
            (&runtime, &observed),
            false,
            "exact configuration is ineligible for the current signature",
        );
    }
}
