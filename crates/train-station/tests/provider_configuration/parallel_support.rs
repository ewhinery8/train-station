//! Helper schedules and rank probes for provider tests that need library workers.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use train_station::kernel::{
    CandidateAdmission, ConfigurationIdentity, ConfigurationParts, ConfigurationQuery,
    ConfigurationSet, DispatchMode, IsaLane, Kernel, KernelCall, KernelConfiguration,
    KernelIdentity, KernelOutcome, KernelOutput, KernelSignature, KernelSpec, PackingChoice,
    PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{CPU_DEVICE, Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};

pub static SEEN_RANKS: AtomicUsize = AtomicUsize::new(0);
pub static SERIAL_AFFINITY: AtomicU64 = AtomicU64::new(0);
pub static RUN_THREAD: AtomicU64 = AtomicU64::new(0);
pub static RANK_THREAD: AtomicU64 = AtomicU64::new(0);
pub static RANK_ZERO_THREAD: AtomicU64 = AtomicU64::new(0);

/// Re-runs one exact test in a fresh process under a 30 s deadline enforced here (poll, then
/// kill), so the helper needs no `timeout` program and runs the same on Linux and Windows.
pub fn isolate_quiet_process(flag: &str, exact: &str) -> bool {
    use std::io::Read;
    use std::process::Stdio;

    if std::env::var(flag).as_deref() == Ok("1") {
        return false;
    }

    let mut child = std::process::Command::new(std::env::current_exe().expect("exe"))
        .arg(exact)
        .args(["--exact", "--nocapture", "--test-threads", "1"])
        .env(flag, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("child");

    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };

    let stdout = drain(Box::new(child.stdout.take().expect("stdout")));
    let stderr = drain(Box::new(child.stderr.take().expect("stderr")));

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let (success, timed_out) = loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            break (status.success(), false);
        }
        if std::time::Instant::now() >= deadline {
            child.kill().expect("kill child");
            child.wait().expect("reap child");
            break (false, true);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };

    let (stdout, stderr) = (
        stdout.join().expect("stdout"),
        stderr.join().expect("stderr"),
    );

    assert!(
        success && stdout.contains("1 passed"),
        "timed out after 30s: {timed_out}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    true
}

pub const MARK: OperationIdentity = OperationIdentity {
    name: "mark",
    version: "1.0.0",
};

pub struct Mark;

impl Operation for Mark {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        static UNIT: () = ();
        &UNIT
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "mark requires one input"))?;

        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub struct MarkKernel;

// SAFETY: supports admits packed F32. Both schedules write every output element.
unsafe impl Kernel for MarkKernel {
    type Attributes = ();

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && outputs.len() == 1
            && inputs[0].dtype == F32_DTYPE.identity()
            && outputs[0].dtype == F32_DTYPE.identity()
            && inputs[0].device == CPU_DEVICE
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.numel() == inputs[0].layout.numel()
    }

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let mut set = ConfigurationSet::EMPTY;
        let numel = query
            .signature()
            .outputs
            .first()
            .map(|spec| spec.layout.numel() as u64)
            .unwrap_or(0);
        let bytes = numel.saturating_mul(4).saturating_mul(2);
        let work = WorkFacts::analytical((numel, bytes, bytes, bytes), (4, 1, 1), false);

        assert_eq!(
            set.push(
                KernelConfiguration::try_new(ConfigurationParts {
                    identity: ConfigurationIdentity::new("external-serial", "1.0.0"),
                    resources: ResourceRequirements::new(1),
                    isa: IsaLane::Scalar,
                    tail: TailStrategy::ScalarCleanup,
                    packing: PackingChoice::Direct,
                    traversal: Traversal::StridedDirect,
                    replay: true,
                    tiles: (0, 1, 0),
                    mr: 0,
                    nr: 0,
                    partition: PartitionMode::Static,
                    work,
                })
                .expect("serial configuration"),
            ),
            CandidateAdmission::Admitted
        );
        assert_eq!(
            set.push(
                KernelConfiguration::try_new(ConfigurationParts {
                    identity: ConfigurationIdentity::new("external-team", "1.0.0"),
                    resources: ResourceRequirements::new(2),
                    isa: IsaLane::Scalar,
                    tail: TailStrategy::SmallerEdgeTile,
                    packing: PackingChoice::Direct,
                    traversal: Traversal::PackedElementwise,
                    replay: true,
                    tiles: (0, 1, 0),
                    mr: 0,
                    nr: 0,
                    partition: PartitionMode::Static,
                    work,
                })
                .expect("team configuration"),
            ),
            CandidateAdmission::Admitted
        );

        set
    }

    fn run(
        &self,
        _attributes: &(),
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let configuration = call.configuration().expect("bound configuration");
        let marker = match (configuration.workers(), configuration.tail()) {
            (1, TailStrategy::ScalarCleanup) => 1.0f32,
            (2, TailStrategy::SmallerEdgeTile) => 2.0,
            _ => 0.0,
        };
        let numel = call.outputs()[0].spec().layout.numel();
        let workers = configuration.workers().max(1) as usize;
        RUN_THREAD.store(thread_key(), Ordering::Release);

        if workers == 1 {
            // Placed serial: grant stays on the owner; schedule facts travel with the job.
            assert!(call.grant().is_none_or(|grant| grant.team_size() == 1));
            SERIAL_AFFINITY.store(current_affinity_code(), Ordering::Release);
            write_span(&mut call.outputs()[0], (0, numel), marker);
            return Ok(KernelOutcome::Ready);
        }

        // Multi-worker: Kernel::run stays on the owner; ranks write on workers.
        assert!(
            call.grant()
                .is_some_and(|grant| grant.team_size() >= workers)
        );
        let output = call.outputs()[0].as_mut_ptr() as usize;
        call.run_ranked(workers, move |rank| {
            SEEN_RANKS.fetch_or(1usize << rank.min(63), Ordering::Relaxed);
            if rank == 0 {
                RANK_ZERO_THREAD.store(thread_key(), Ordering::Release);
            } else if rank == 1 {
                RANK_THREAD.store(thread_key(), Ordering::Release);
            }

            if rank >= workers {
                return;
            }
            let start = rank * numel / workers;
            let end = (rank + 1) * numel / workers;
            // SAFETY: ranks cover disjoint packed F32 output elements.
            unsafe {
                let mut slot = (output as *mut f32).add(start);
                for _ in start..end {
                    slot.write(marker);
                    slot = slot.add(1);
                }
            }
        })?;

        Ok(KernelOutcome::Ready)
    }
}

pub fn current_affinity_code() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/thread-self/status") else {
        return u64::MAX;
    };

    let Some(line) = status
        .lines()
        .find(|line| line.starts_with("Cpus_allowed_list:"))
    else {
        return u64::MAX;
    };

    let list = line.split(':').nth(1).unwrap_or("").trim();
    list.parse::<u32>()
        .map(|cpu| u64::from(cpu).saturating_add(1))
        .unwrap_or(u64::MAX)
}

pub fn thread_key() -> u64 {
    // Stable per-thread token for comparing owner versus worker execution sites.
    let id = format!("{:?}", std::thread::current().id());
    let mut hash = 0u64;

    for byte in id.bytes() {
        hash = hash.wrapping_mul(131).wrapping_add(u64::from(byte));
    }

    hash.max(1)
}

pub fn write_span(output: &mut KernelOutput<'_>, span: (usize, usize), value: f32) {
    let ptr = output.as_mut_ptr();

    // SAFETY: the caller passes a packed exclusive F32 span inside `numel`.
    unsafe {
        let mut slot = ptr.cast::<f32>().add(span.0);
        for _ in span.0..span.1 {
            slot.write(value);
            slot = slot.add(1);
        }
    }
}

pub struct MarkProvider;

impl Provider for MarkProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_operation::<Mark>(OperationSpec {
            identity: MARK,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            KernelSpec {
                operation: MARK,
                identity: KernelIdentity {
                    name: "mark_cpu",
                    version: "1.0.0",
                },
                priority: 1,
                provider: ProviderIdentity::of::<MarkProvider>("1.0.0"),
            },
            MarkKernel,
        )
    }
}

pub fn marked(schedule: (&str, u32)) -> (Vec<f32>, train_station::kernel::SelectedPath) {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(
            DispatchMode::force_schedule(("mark_cpu", "1.0.0"), schedule)
                .require_provider(ProviderIdentity::of::<MarkProvider>("1.0.0")),
        )
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(MarkProvider)
        .expect("provider")
        .build()
        .expect("runtime");

    let values = runtime.enter(|| {
        let input = Tensor::from_slice(&[0.0f32; 8]).expect("input");
        input
            .apply(Mark)
            .expect("mark")
            .to_vec::<f32>()
            .expect("values")
    });

    let path = runtime.selected_paths()[0];
    (values, path)
}
