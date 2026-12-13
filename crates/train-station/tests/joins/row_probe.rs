//! Public kernel wrapper observing Stack's owner entry and actual bound grant.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::thread::ThreadId;

use train_station::kernel::{
    ConfigurationQuery, ConfigurationSet, DispatchMode, Kernel, KernelCall, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::kernels::StackCpuKernel;
use train_station::operation::OperationIdentity;
use train_station::runtime::{CpuExecutionOptions, CpuExecutor, CpuThreading, ProviderIdentity};
use train_station::{BuiltinCpuProvider, Runtime, TensorError};

#[derive(Debug, Default)]
pub(super) struct ProbeState {
    pub grant: AtomicUsize,
    pub runs: AtomicUsize,
}

#[derive(Debug)]
struct StackProbe {
    owner: ThreadId,
    state: Arc<ProbeState>,
}

// SAFETY: delegates every signature, schedule and output write to StackCpuKernel.
unsafe impl Kernel for StackProbe {
    type Attributes = usize;

    fn supports(&self, dim: &usize, signature: KernelSignature<'_>) -> bool {
        StackCpuKernel::<0>.supports(dim, signature)
    }

    fn configurations(&self, dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        StackCpuKernel::<0>.configurations(dim, query)
    }

    fn run(&self, dim: &usize, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        assert_eq!(std::thread::current().id(), self.owner);
        self.state.grant.store(
            call.grant().map_or(1, |grant| grant.team_size()),
            Ordering::Relaxed,
        );
        self.state.runs.fetch_add(1, Ordering::Relaxed);
        StackCpuKernel::<0>.run(dim, call)
    }
}

pub(super) fn runtime(
    schedule: Option<(&'static str, u32)>,
    threading: CpuThreading,
) -> (Runtime, Arc<ProbeState>) {
    let options = CpuExecutionOptions::new()
        .with_max_workers(8)
        .with_threading(threading);
    let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
    let state = Arc::new(ProbeState::default());
    let mut builder = Runtime::builder()
        .cpu_executor(executor)
        .cpu_execution(options)
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap();

    if let Some(schedule) = schedule {
        builder = builder.dispatch_mode(DispatchMode::force_schedule(
            ("stack_probe", "1.0.0"),
            schedule,
        ));
    }

    builder
        .register_kernel(
            KernelSpec {
                operation: OperationIdentity {
                    name: "stack",
                    version: "1.0.0",
                },
                identity: KernelIdentity {
                    name: "stack_probe",
                    version: "1.0.0",
                },
                priority: i32::MAX,
                provider: ProviderIdentity::of::<StackProbe>("1.0.0"),
            },
            StackProbe {
                owner: std::thread::current().id(),
                state: Arc::clone(&state),
            },
        )
        .unwrap();

    (builder.build().unwrap(), state)
}

// A private process prevents other tests' process-wide admissions from shrinking
// a deliberately forced team.
pub(super) fn isolate(exact: &str) -> bool {
    const FLAG: &str = "TS_STACK_ROW_CHILD";
    if std::env::var(FLAG).as_deref() == Ok(exact) {
        return false;
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([exact, "--exact", "--nocapture", "--test-threads=1"])
        .env(FLAG, exact)
        .output()
        .unwrap();

    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    true
}
