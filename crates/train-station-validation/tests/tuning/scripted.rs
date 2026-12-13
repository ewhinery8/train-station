//! A scripted kernel provider for public-API tuning acceptance: three operations
//! (pure and total, content-fallible, random) over one kernel whose schedules differ in
//! a busy-wait duration and in whether they write wrong bits.
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use train_station::kernel::{
    ConfigurationIdentity, ConfigurationMode, ConfigurationParts, ConfigurationQuery,
    ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall, KernelConfiguration,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, PackingChoice, PartitionMode,
    ResourceRequirements, SelectionKind, TailStrategy, Traversal, WorkFacts,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{
    CpuExecutionOptions, CpuExecutor, CpuThreading, Provider, ProviderIdentity, TuningPolicy,
};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, Runtime, RuntimeBuilder, Tensor, TensorError};

pub const ELEMENTS: usize = 256;

/// One scripted schedule of the probe kernel.
#[derive(Clone, Copy)]
pub struct Schedule {
    pub name: &'static str,
    pub workers: u32,
    pub spin_micros: u64,
    pub wrong: bool,
    pub replay: bool,
}

pub const BASE: Schedule = Schedule {
    name: "scripted-base",
    workers: 1,
    spin_micros: 40,
    wrong: false,
    replay: true,
};
pub const FAST: Schedule = Schedule {
    name: "scripted-fast",
    workers: 1,
    spin_micros: 4,
    wrong: false,
    replay: true,
};
pub const WRONG: Schedule = Schedule {
    name: "scripted-wrong",
    workers: 1,
    spin_micros: 1,
    wrong: true,
    replay: true,
};
pub const SLOW: Schedule = Schedule {
    name: "scripted-slow",
    workers: 1,
    spin_micros: 200,
    wrong: false,
    replay: true,
};

/// Doubles an `f32` vector with a schedule-dependent busy wait.
pub struct ScaleKernel {
    script: Vec<Schedule>,
    runs: Arc<[AtomicU64; 4]>,
}

impl ScaleKernel {
    fn configuration(schedule: &Schedule, numel: usize) -> KernelConfiguration {
        let bytes = numel as u64 * 8;
        KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(schedule.name, "1.0.0"),
            resources: ResourceRequirements::new(schedule.workers),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::PackedElementwise,
            replay: schedule.replay,
            tiles: (0, 0, 0),
            mr: 0,
            nr: 0,
            partition: PartitionMode::Static,
            work: WorkFacts::analytical((numel as u64, bytes, bytes, bytes), (4, 1, 1), false),
        })
        .expect("scripted configuration")
    }
}

// SAFETY: `supports` admits one contiguous f32 input and an equal-shape output. `run`
// writes every output element once and reads only initialized input elements.
unsafe impl Kernel for ScaleKernel {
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

        let page: &[Schedule] = match query.mode() {
            ConfigurationMode::Seed => &self.script[..1],
            ConfigurationMode::Propose { page: 0 } => &self.script,
            ConfigurationMode::Propose { .. } => &[],
        };

        for schedule in page {
            if schedule.workers <= query.worker_limit() {
                set.push(Self::configuration(schedule, numel));
            }
        }

        set
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let configuration = call.configuration().expect("bound configuration");
        let (index, schedule) = self
            .script
            .iter()
            .enumerate()
            .find(|(_, schedule)| schedule.name == configuration.identity().name())
            .expect("scripted schedule");

        self.runs[index].fetch_add(1, Ordering::Relaxed);

        let numel = call.inputs()[0].spec().layout.numel();
        let source = call.inputs()[0].as_ptr().cast::<f32>();
        let target = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for element in 0..numel {
            // SAFETY: contiguous f32 spans of `numel` elements; the output is exclusive.
            unsafe {
                let value = source.add(element).read() * 2.0;
                let wrong = schedule.wrong && element == 0;
                target
                    .add(element)
                    .write(if wrong { value + 1.0 } else { value });
            }
        }

        let until = Instant::now() + Duration::from_micros(schedule.spin_micros);
        while Instant::now() < until {
            std::hint::spin_loop();
        }

        Ok(KernelOutcome::Ready)
    }
}

/// `MODE` 0: pure and total. 1: pure but content-fallible. 2: draws random numbers.
#[derive(Clone, Copy)]
pub struct Scale<const MODE: u8>;

impl<const MODE: u8> Operation for Scale<MODE> {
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

pub const IDENTITIES: [OperationIdentity; 3] = [
    OperationIdentity {
        name: "scripted_scale",
        version: "1.0.0",
    },
    OperationIdentity {
        name: "scripted_scale_fallible",
        version: "1.0.0",
    },
    OperationIdentity {
        name: "scripted_scale_random",
        version: "1.0.0",
    },
];

/// Installs the three scripted operations, each with its own kernel.
#[derive(Clone)]
pub struct ScaleProvider {
    pub script: Vec<Schedule>,
    runs: Arc<[AtomicU64; 4]>,
}

impl ScaleProvider {
    pub fn new(script: &[Schedule]) -> Self {
        Self {
            script: script.to_vec(),
            runs: Arc::new(std::array::from_fn(|_| AtomicU64::new(0))),
        }
    }

    pub fn runs_of(&self, schedule: &Schedule) -> u64 {
        let index = self
            .script
            .iter()
            .position(|candidate| candidate.name == schedule.name)
            .expect("scripted schedule");
        self.runs[index].load(Ordering::Relaxed)
    }

    fn kernel(&self) -> ScaleKernel {
        ScaleKernel {
            script: self.script.clone(),
            runs: Arc::clone(&self.runs),
        }
    }
}

pub fn operation_spec(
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

impl Provider for ScaleProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let provider = ProviderIdentity::of::<ScaleProvider>("1.0.0")
            .with_portable_name("train-station-validation::scripted-scale");

        let total = FailureBehavior::ContentTotal;
        builder.register_operation::<Scale<0>>(operation_spec(
            IDENTITIES[0],
            EffectSet::PURE,
            total,
        ))?;
        builder.register_operation::<Scale<1>>(operation_spec(
            IDENTITIES[1],
            EffectSet::PURE,
            FailureBehavior::ContentFallible,
        ))?;
        builder.register_operation::<Scale<2>>(operation_spec(
            IDENTITIES[2],
            EffectSet::RANDOM,
            total,
        ))?;

        for (index, identity) in IDENTITIES.iter().enumerate() {
            builder.register_kernel(
                KernelSpec {
                    operation: *identity,
                    identity: KernelIdentity {
                        name: [
                            "scripted_cpu",
                            "scripted_fallible_cpu",
                            "scripted_random_cpu",
                        ][index],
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

/// Gates of one byte and one flop so that a small test tensor is a tuning subject.
pub fn eager() -> TuningPolicy {
    TuningPolicy::new()
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
}

pub fn caller_only(workers: u32) -> (Arc<CpuExecutor>, CpuExecutionOptions) {
    let options = CpuExecutionOptions::new()
        .with_max_workers(workers)
        .with_threading(CpuThreading::CallerOnly);
    (
        Arc::new(CpuExecutor::try_new(options.clone()).expect("executor")),
        options,
    )
}

pub fn runtime(provider: &ScaleProvider, policy: TuningPolicy) -> Runtime {
    let (executor, options) = caller_only(1);
    Runtime::builder()
        .tuning(policy)
        .dispatch_trace_limit(64)
        .cpu_executor(executor)
        .cpu_execution(options)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(provider.clone())
        .expect("scripted")
        .build()
        .expect("runtime")
}

/// Applies `Scale<MODE>` to a fresh tensor and checks every published bit.
pub fn call<const MODE: u8>(runtime: &Runtime, elements: usize) -> (Option<String>, SelectionKind) {
    runtime.clear_selected_paths();

    runtime.enter(|| {
        let data: Vec<f32> = (0..elements).map(|index| index as f32 + 0.25).collect();
        let input = Tensor::from_slice(&data).expect("input");
        let output = input.apply(Scale::<MODE>).expect("apply");
        let values = output.to_vec::<f32>().expect("values");

        assert!(
            values
                .iter()
                .zip(&data)
                .all(|(got, source)| got.to_bits() == (source * 2.0).to_bits()),
            "a published result is the semantic fallback's, bit for bit"
        );
    });

    runtime
        .selected_paths()
        .iter()
        .rev()
        .find(|path| path.name.starts_with("scripted"))
        .map(|path| {
            (
                Some(path.configuration().name().to_owned()),
                path.selection(),
            )
        })
        .expect("a scripted dispatch was traced")
}

/// Calls until one more session concludes or `limit` calls pass.
pub fn tune(runtime: &Runtime, limit: usize) -> usize {
    let concluded = |runtime: &Runtime| {
        let stats = runtime.tuning_stats();
        stats.measured() + stats.inconclusive()
    };

    let before = concluded(runtime);
    for count in 1..=limit {
        call::<0>(runtime, ELEMENTS);
        if concluded(runtime) > before {
            return count;
        }
    }

    limit
}

pub fn measured(provider: &ScaleProvider) -> Runtime {
    let runtime = runtime(provider, eager());
    tune(&runtime, 600);

    assert_eq!(
        runtime.tuning_stats().measured(),
        1,
        "{:?}",
        runtime.tuning_stats()
    );

    runtime
}

/// Recomputes the trailing FNV-1a 64 checksum of an export after an edit.
pub fn reseal(mut blob: Vec<u8>) -> Vec<u8> {
    let body = blob.len() - 8;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;

    for byte in &blob[..body] {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }

    blob[body..].copy_from_slice(&hash.to_le_bytes());
    blob
}
