//! Test kit: a scripted probe operation, a fake clock and call helpers.
//!
//! The probe computes `output = input * 2`. Each scripted schedule has a name, a team, a
//! cost the kernel adds to the fake clock when it runs, and whether it writes wrong bits
//! or is replay-safe. The fake clock is thread-local: kernels run on the owner thread.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::kernel::{ConfigurationMode, KernelIdentity};

use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet,
    DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall, KernelConfiguration, KernelOutcome,
    KernelSignature, KernelSpec, PackingChoice, PartitionMode, ResourceRequirements, SelectedPath,
    TailStrategy, Traversal, WorkFacts,
};
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::runtime::{Provider, ProviderIdentity, TuningPolicy};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, Runtime, RuntimeBuilder, Tensor, TensorError};

thread_local! {
    static NOW: Cell<u64> = const { Cell::new(0) };
    static FAST_PERCENT: Cell<u64> = const { Cell::new(100) };
    static NOISY_RUNS: Cell<usize> = const { Cell::new(0) };
}

pub(in super::super) fn fake_clock() -> u64 {
    NOW.get()
}

pub(in super::super) fn advance_clock(nanos: u64) {
    NOW.set(NOW.get() + nanos);
}

/// Scales the cost of every schedule named `probe-fast`: models a value distribution
/// that makes the tuned schedule slower while its bits stay identical.
pub(in super::super) fn scale_fast(percent: u64) {
    FAST_PERCENT.set(percent);
}

/// One scripted schedule of the probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in super::super) struct Spec {
    pub(in super::super) name: &'static str,
    pub(in super::super) tile: u16,
    pub(in super::super) workers: u32,
    pub(in super::super) cost: u64,
    pub(in super::super) wrong: bool,
    pub(in super::super) replay: bool,
}

pub(in super::super) const fn spec(name: &'static str, workers: u32, cost: u64) -> Spec {
    Spec {
        name,
        tile: 0,
        workers,
        cost,
        wrong: false,
        replay: true,
    }
}

pub(in super::super) const BASE: Spec = spec("probe-base", 1, 1000);
pub(in super::super) const FAST: Spec = spec("probe-fast", 1, 400);
pub(in super::super) const SLOW: Spec = spec("probe-slow", 1, 3000);
pub(in super::super) const WRONG: Spec = Spec {
    wrong: true,
    ..spec("probe-wrong", 1, 300)
};
#[cfg(feature = "parallel")]
pub(in super::super) const TEAM2: Spec = spec("probe-team2", 2, 300);
/// Median just under the base and a wide spread: faster on paper, not beyond noise.
pub(in super::super) const NOISY: Spec = spec("probe-noisy", 1, 800);
const NOISY_COSTS: [u64; 6] = [800, 1500, 950, 500, 1400, 600];

/// `count` replay-safe schedules, each a little faster than the base.
pub(in super::super) fn faster(count: u16) -> Vec<Spec> {
    (1..=count)
        .map(|tile| Spec {
            tile,
            ..spec("probe-many", 1, 900 - u64::from(tile))
        })
        .collect()
}

/// A probe configuration distinguished only by its `tile`, for list-level tests.
pub(in super::super) fn configuration_with_tile(tile: u16) -> KernelConfiguration {
    ProbeKernel::configuration(
        &Spec {
            tile,
            ..spec("probe-many", 1, 900)
        },
        64,
    )
}

/// A probe configuration of `workers` and a distinguishing `tile`, for list-level tests.
pub(in super::super) fn configuration_with_team(workers: u32, tile: u16) -> KernelConfiguration {
    ProbeKernel::configuration(
        &Spec {
            tile,
            ..spec("probe-many", workers, 900)
        },
        64,
    )
}

pub(in super::super) struct ProbeKernel {
    /// Schedules proposed on page zero, base first.
    pub(in super::super) script: Vec<Spec>,
    /// Most workers any run was given, across all schedules.
    pub(in super::super) widest: Arc<AtomicU32>,
}

impl ProbeKernel {
    fn configuration(spec: &Spec, numel: usize) -> KernelConfiguration {
        let bytes = numel as u64 * 8;
        KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(spec.name, "1.0.0"),
            resources: ResourceRequirements::new(spec.workers),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::PackedElementwise,
            replay: spec.replay,
            tiles: (spec.tile, 0, 0),
            mr: 0,
            nr: 0,
            partition: PartitionMode::Static,
            work: WorkFacts::analytical((numel as u64, bytes, bytes, bytes), (4, 1, 1), false),
        })
        .expect("probe configuration")
    }
}

// SAFETY: `supports` admits only one contiguous f32 input and an equal-shape f32 output.
// `run` writes every output element once and reads only initialized input elements.
unsafe impl Kernel for ProbeKernel {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.outputs.len() == 1
            && signature.inputs[0].layout.is_contiguous()
            && signature.inputs[0].layout.byte_offset() == 0
            && signature.inputs[0].shape() == signature.outputs[0].shape()
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let numel = query.output_layout().map_or(0, Layout::numel);
        let mut set = ConfigurationSet::EMPTY;

        let page: &[Spec] = match query.mode() {
            ConfigurationMode::Seed => &self.script[..1],
            ConfigurationMode::Propose { page } => {
                let from = usize::from(page) * crate::kernel::MAX_CANDIDATES;
                self.script.get(from..).map_or(&[], |rest| {
                    &rest[..rest.len().min(crate::kernel::MAX_CANDIDATES)]
                })
            }
        };

        for spec in page {
            if spec.workers <= query.worker_limit() {
                set.push(Self::configuration(spec, numel));
            }
        }

        if let ConfigurationMode::Propose { page } = query.mode() {
            let shown = (usize::from(page) + 1) * crate::kernel::MAX_CANDIDATES;
            return set.with_omitted(self.script.len().saturating_sub(shown));
        }

        set
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let configuration = call.configuration().expect("bound configuration");
        let spec = self
            .script
            .iter()
            .find(|spec| {
                spec.name == configuration.identity().name() && spec.tile == configuration.tile_m()
            })
            .expect("scripted schedule");

        self.widest
            .fetch_max(configuration.workers(), Ordering::AcqRel);

        let numel = call.inputs()[0].spec().layout.numel();
        let source = call.inputs()[0].as_ptr().cast::<f32>();
        let target = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for index in 0..numel {
            // SAFETY: contiguous f32 spans of `numel` elements; the output is exclusive.
            unsafe {
                let value = source.add(index).read() * 2.0;
                target
                    .add(index)
                    .write(if spec.wrong { value + 1.0 } else { value });
            }
        }

        let scale = if spec.name == "probe-fast" {
            FAST_PERCENT.get()
        } else {
            100
        };
        let cost = if spec.name == "probe-noisy" {
            let run = NOISY_RUNS.get();
            NOISY_RUNS.set(run + 1);
            NOISY_COSTS[run % NOISY_COSTS.len()]
        } else {
            spec.cost * scale / 100
        };

        advance_clock(cost);
        Ok(KernelOutcome::Ready)
    }
}

/// `MODE` 0: pure and total. 1: pure but content-fallible. 2: draws random numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in super::super) struct Probe<const MODE: u8>;

impl<const MODE: u8> Operation for Probe<MODE> {
    const FAILURE: FailureBehavior = if MODE == 1 {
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
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), 4)?,
            input.device,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([MODE]))
    }
}

const IDENTITIES: [OperationIdentity; 3] = [
    OperationIdentity {
        name: "probe",
        version: "1.0.0",
    },
    OperationIdentity {
        name: "probe_fallible",
        version: "1.0.0",
    },
    OperationIdentity {
        name: "probe_random",
        version: "1.0.0",
    },
];

/// Installs the three probe operations, each with its own scripted kernel.
pub(in super::super) struct ProbeProvider {
    pub(in super::super) script: Vec<Spec>,
    pub(in super::super) widest: Arc<AtomicU32>,
    pub(in super::super) identity: ProviderIdentity,
}

impl ProbeProvider {
    pub(in super::super) fn new(script: Vec<Spec>) -> Self {
        Self {
            script,
            widest: Arc::new(AtomicU32::new(0)),
            identity: ProviderIdentity::of::<ProbeProvider>("1.0.0")
                .with_portable_name("train-station-tests::probe"),
        }
    }

    fn kernel(&self) -> ProbeKernel {
        ProbeKernel {
            script: self.script.clone(),
            widest: Arc::clone(&self.widest),
        }
    }
}

fn operation_spec(
    identity: OperationIdentity,
    effects: EffectSet,
    failure: FailureBehavior,
) -> OperationSpec {
    OperationSpec {
        identity,
        domain: OperationDomain::ANY,
        effects,
        failure,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh],
    }
}

impl Provider for ProbeProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let provider = self.identity;
        let total = FailureBehavior::ContentTotal;

        builder.register_operation::<Probe<0>>(operation_spec(
            IDENTITIES[0],
            EffectSet::PURE,
            total,
        ))?;
        builder.register_operation::<Probe<1>>(operation_spec(
            IDENTITIES[1],
            EffectSet::PURE,
            FailureBehavior::ContentFallible,
        ))?;
        builder.register_operation::<Probe<2>>(operation_spec(
            IDENTITIES[2],
            EffectSet::RANDOM,
            total,
        ))?;

        for (index, identity) in IDENTITIES.iter().enumerate() {
            builder.register_kernel(
                KernelSpec {
                    operation: *identity,
                    identity: KernelIdentity {
                        name: ["probe_cpu", "probe_fallible_cpu", "probe_random_cpu"][index],
                        version: "1.0.0",
                    },
                    priority: DEFAULT_KERNEL_PRIORITY,
                    provider,
                },
                self.kernel(),
            )?;
        }

        Ok(())
    }
}

/// A policy that tunes small test tensors: the work gates are one byte and one flop.
pub(in super::super) fn eager() -> TuningPolicy {
    TuningPolicy::new()
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
}

pub(in super::super) fn runtime_with(script: Vec<Spec>, policy: TuningPolicy) -> Runtime {
    runtime_on(ProbeProvider::new(script), policy)
}

pub(in super::super) fn runtime_on(provider: ProbeProvider, policy: TuningPolicy) -> Runtime {
    builder_with(provider, policy).build().expect("runtime")
}

fn builder_with(provider: ProbeProvider, policy: TuningPolicy) -> RuntimeBuilder {
    Runtime::builder()
        .tuning(policy)
        .tuning_clock(fake_clock)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(provider)
        .expect("probe")
}

/// A runtime on a shared executor, optionally limited to `workers` for its client.
pub(in super::super) fn runtime_shared(
    provider: ProbeProvider,
    policy: TuningPolicy,
    shared: (Arc<crate::runtime::CpuExecutor>, Option<u32>),
) -> Runtime {
    let mut builder = builder_with(provider, policy).cpu_executor(shared.0);
    if let Some(workers) = shared.1 {
        builder = builder
            .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(workers));
    }

    builder.build().expect("runtime")
}

/// Applies the probe to a fresh tensor of `numel` elements and checks the doubled values.
pub(in super::super) fn probe<const MODE: u8>(
    runtime: &Runtime,
    numel: usize,
) -> Vec<SelectedPath> {
    runtime.clear_selected_paths();
    runtime.enter(|| {
        let data: Vec<f32> = (0..numel).map(|index| index as f32 + 0.25).collect();
        let input = Tensor::from_slice(&data).expect("input");

        let output = runtime.with_dispatch_trace(64, || {
            let output = input.apply(Probe::<MODE>).expect("apply");
            output.to_vec::<f32>().expect("values")
        });

        assert!(
            output
                .iter()
                .zip(&data)
                .all(|(got, source)| got.to_bits() == (source * 2.0).to_bits()),
            "a published result is the incumbent's, bit for bit"
        );
    });

    runtime.selected_paths()
}

/// The path recorded by the probe kernel, ignoring constructor dispatches.
pub(in super::super) fn last(paths: &[SelectedPath]) -> SelectedPath {
    *paths
        .iter()
        .rev()
        .find(|path| path.name == "probe_cpu")
        .expect("a probe dispatch was recorded")
}

/// Runs the probe until one more session concludes or `limit` calls pass.
pub(in super::super) fn tune(runtime: &Runtime, numel: usize, limit: usize) -> usize {
    let concluded = |runtime: &Runtime| {
        let stats = runtime.tuning_stats();
        stats.measured()
            + stats.inconclusive()
            + stats.declined(crate::runtime::TuningDecline::TooLong)
    };
    let before = concluded(runtime);

    for call in 1..=limit {
        probe::<0>(runtime, numel);
        if concluded(runtime) > before {
            return call;
        }
    }

    limit
}
