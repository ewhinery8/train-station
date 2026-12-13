//! Scripted timings prove that a proposal winner's bound tuple is the replay input.

use std::cell::Cell;

use crate::execution::tests::dispatch_tests::{ECHO, Echo, EchoKernel, kernel_spec, unary_spec};
use crate::kernel::{
    ConfigurationIdentity, ConfigurationMode, ConfigurationParameters, ConfigurationParts,
    ConfigurationQuery, ConfigurationSet, DispatchMode, IsaLane, Kernel, KernelCall,
    KernelConfiguration, KernelOutcome, KernelSignature, PackingChoice, PartitionMode,
    ResourceRequirements, SelectedPath, SelectionKind, TailStrategy, Traversal, WorkFacts,
};
use crate::operation::{FailureBehavior, InferredOutputs, Operation, OperationKey, TensorSpec};
use crate::runtime::{CpuExecutionOptions, CpuThreading, ProviderIdentity, TuningPolicy};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, Runtime, Tensor, TensorError};

thread_local! {
    static NOW: Cell<u64> = const { Cell::new(0) };
    static OBSERVED: Cell<Option<ConfigurationParameters>> = const { Cell::new(None) };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct BlockedCopy;

impl Operation for BlockedCopy {
    type Attributes = ();
    type Output = Tensor;
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Echo::infer(&(), inputs)
    }

    fn key(_: &()) -> Option<OperationKey> {
        Echo::key(&())
    }
}

fn configuration(block: u16) -> KernelConfiguration {
    KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("same-blocked-copy", "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::PrivatePanel,
        traversal: Traversal::MatmulMnk,
        replay: true,
        tiles: (16, 16, block),
        mr: 4,
        nr: 8,
        partition: PartitionMode::Dynamic,
        work: WorkFacts::analytical((64, 512, 512, 512), (4, 1, 1), false),
    })
    .unwrap()
}

// SAFETY: delegates eligibility and complete output initialization to EchoKernel::Copy.
// Configuration metadata and scripted clock changes do not alter the copied values.
unsafe impl Kernel for BlockedCopy {
    type Attributes = ();

    fn supports(&self, attributes: &(), signature: KernelSignature<'_>) -> bool {
        EchoKernel::Copy.supports(attributes, signature)
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let mut set = ConfigurationSet::EMPTY;
        let blocks: &[u16] = match query.mode() {
            ConfigurationMode::Seed => &[8, 16],
            ConfigurationMode::Propose { page: 0 } => &[8, 16],
            ConfigurationMode::Propose { page: 1 } => &[32],
            ConfigurationMode::Propose { .. } => &[],
        };

        for &block in blocks {
            set.push(configuration(block));
        }

        if query.mode() == (ConfigurationMode::Propose { page: 0 }) {
            set.with_omitted(1)
        } else {
            set
        }
    }

    fn run(&self, attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let parameters = call.configuration().unwrap().parameters();
        OBSERVED.set(Some(parameters));
        let cost = if parameters.tile_k() == 32 { 100 } else { 1000 };
        NOW.set(NOW.get() + cost);

        EchoKernel::Copy.run(attributes, call)
    }
}

fn runtime(mode: DispatchMode) -> Runtime {
    let mut builder = Runtime::builder()
        .fusion(false)
        .dispatch_trace_limit(8)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(mode)
        .tuning(
            TuningPolicy::new()
                .with_gate_issued_bytes(1)
                .with_gate_flops(1),
        )
        .tuning_clock(|| NOW.get())
        .install(BuiltinCpuProvider)
        .unwrap();

    let mut operation = unary_spec(ECHO);
    operation.failure = FailureBehavior::ContentTotal;

    builder
        .register_operation::<BlockedCopy>(operation)
        .unwrap();
    builder
        .register_kernel(
            kernel_spec(
                ECHO,
                "blocked_copy",
                ProviderIdentity::of::<BlockedCopy>("1.0.0"),
            ),
            BlockedCopy,
        )
        .unwrap();

    builder.build().unwrap()
}

fn run(runtime: &Runtime) -> SelectedPath {
    runtime.clear_selected_paths();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[3.0f32; 64]).unwrap();
        assert_eq!(
            input.apply(BlockedCopy).unwrap().to_vec::<f32>().unwrap(),
            [3.0; 64]
        );
    });
    *runtime.selected_paths().last().unwrap()
}

#[test]
fn a_proposal_only_winner_replays_the_reported_blocking() {
    let automatic = runtime(DispatchMode::automatic());
    assert_eq!(run(&automatic).parameters(), configuration(8).parameters());

    for _ in 0..80 {
        run(&automatic);
    }

    let winner = run(&automatic);
    assert_eq!(winner.selection(), SelectionKind::Measured);
    assert_eq!(winner.parameters(), configuration(32).parameters());
    assert_eq!(OBSERVED.get(), Some(winner.parameters()));
    assert!(automatic.tuning_stats().trial_runs() > 0);

    let exact = runtime(DispatchMode::force_exact(
        (winner.name, winner.version),
        winner.provider().unwrap(),
        winner.parameters(),
    ));
    assert_eq!(run(&exact).parameters(), winner.parameters());
    assert_eq!(OBSERVED.get(), Some(winner.parameters()));
    assert_eq!(exact.tuning_stats().trial_runs(), 0);
}
