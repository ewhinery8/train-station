//! Public extension proofs for dependency submission and bounded retirement.
mod gradient;
mod q3;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::memory::AllocationRequest;
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{
    AllocationHandle, Completion, CpuExecutionOptions, CpuThreading, Device, EventId,
    ProviderIdentity, StreamId, Submission, SubmissionResources,
};
use train_station::tensor::Layout;
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

use super::support::{FOREIGN, Fake, Gate, State};

#[derive(Debug, Default)]
struct Job {
    submitted: Gate,
    ready: Gate,
    release: Gate,
    done: Gate,
    observed: Gate,
    failed: AtomicBool,
}

#[derive(Debug)]
struct Control {
    jobs: Vec<Arc<Job>>,
    calls: AtomicUsize,
    copies: AtomicUsize,
    alive_code: Arc<AtomicUsize>,
}

impl Control {
    fn new() -> Arc<Self> {
        let jobs: Vec<_> = (0..128).map(|_| Arc::new(Job::default())).collect();

        for job in &jobs[1..] {
            job.release.open();
        }

        Arc::new(Self {
            jobs,
            calls: AtomicUsize::new(0),
            copies: AtomicUsize::new(96),
            alive_code: Arc::new(AtomicUsize::new(0)),
        })
    }
}

struct Finished(Arc<Job>);
// SAFETY: done follows every access, including failed predecessors/partial launch.
unsafe impl Completion for Finished {
    fn wait(&self) -> Result<(), TensorError> {
        self.0.observed.open();
        self.0.done.wait();
        if self.0.failed.load(Ordering::Acquire) {
            Err(TensorError::new(
                ErrorKind::Execution,
                "controlled dependency failure",
            ))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        // Gate's implementation has one wait owner, supplied by Submission's OnceLock.
        self.0.done.is_open()
    }
}

struct Raw {
    source: *const u8,
    destination: *mut u8,
    bytes: usize,
}
// SAFETY: core retains the exact input/output owners through returned last access.
unsafe impl Send for Raw {}
impl Raw {
    fn launch(self, job: Arc<Job>, dependencies: Vec<Submission>) {
        job.submitted.open();
        std::thread::spawn(move || self.run(job, dependencies));
    }

    fn run(self, job: Arc<Job>, dependencies: Vec<Submission>) {
        let failure = dependencies
            .iter()
            .any(|dependency| dependency.wait().is_err());

        if !failure {
            // SAFETY: dependencies established initialization; exclusive destination
            // and initialized source spans remain retained by the core submission.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.source,
                    self.destination,
                    if job.failed.load(Ordering::Acquire) {
                        self.bytes / 2
                    } else {
                        self.bytes
                    },
                );
            }

            job.ready.open();
            job.release.wait();

            if self.bytes != 0 {
                // SAFETY: a real last reader after output readiness, still retained.
                std::hint::black_box(unsafe { self.source.read() });
            }
        }

        job.failed.fetch_or(failure, Ordering::Release);
        drop(dependencies);
        job.done.open();
    }
}

#[derive(Clone, Copy)]
struct Chain<const EFFECT: bool>(usize);
impl<const EFFECT: bool> Operation for Chain<EFFECT> {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = usize;
    type Output = Tensor;
    fn attributes(&self) -> &usize {
        &self.0
    }

    fn infer(_: &usize, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let input = inputs[0];
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            input.layout.clone(),
            input.device,
        )))
    }

    fn key(index: &usize) -> Option<OperationKey> {
        Some(OperationKey::new(index.to_le_bytes()))
    }
}

struct CopyKernel(Arc<Control>);
impl Drop for CopyKernel {
    fn drop(&mut self) {
        self.0.alive_code.fetch_sub(1, Ordering::SeqCst);
    }
}
// SAFETY: only exact contiguous F32 fake-device spans, byte-preserving full writes;
// predecessors succeed before reads, and all paths retain last-access retirement.
unsafe impl Kernel for CopyKernel {
    type Attributes = usize;
    const CPU_ONLY: bool = false;
    const ACCEPTS_DEPENDENCIES: bool = true;
    fn supports(&self, _: &usize, signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 1
            && signature.inputs[0].device.name() == FOREIGN.name()
            && signature.inputs[0].dtype == train_station::F32_DTYPE.identity()
            && signature.inputs[0].layout.is_contiguous()
    }

    fn run(&self, index: &usize, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        assert!(
            call.grant().is_none(),
            "submission needs no CPU worker grant"
        );

        self.0.calls.fetch_add(1, Ordering::SeqCst);
        let dependencies = call.dependencies().to_vec();
        let offset = call.inputs()[0].spec().layout.byte_offset();

        let raw = Raw {
            source: call.inputs()[0].as_ptr().wrapping_add(offset),
            bytes: call.inputs()[0].spec().layout.numel() * 4,
            destination: call.outputs()[0].as_mut_ptr().wrapping_add(offset),
        };

        let job = Arc::clone(&self.0.jobs[*index]);
        raw.launch(Arc::clone(&job), dependencies);

        // SAFETY: done follows every read/write; scoped allocations are attached by core.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(
                    StreamId::new(call.device().unwrap(), *index as u64 % 2),
                    *index as u64,
                ),
                Finished(job),
                SubmissionResources::new(),
            )
        }))
    }
}

#[derive(Debug)]
struct Backend(Fake, Arc<Control>);
// SAFETY: owned fake backing; dependency-free copies delegate to the audited fake.
// copy_after gates accesses and preserves context-specific last-reader completion.
unsafe impl Device for Backend {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        self.0.allocate(request)
    }

    /// # Safety
    /// The `Device::copy` contract is delegated unchanged to the fake backing device.
    unsafe fn copy(
        &self,
        output: &mut AllocationHandle,
        input: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        // SAFETY: caller supplies the original Device copy ownership contract.
        unsafe { self.0.copy(output, input, bytes) }
    }

    fn supports_dependencies(&self) -> bool {
        true
    }

    fn supports_peer_copy(&self, _source: &AllocationHandle) -> Result<bool, TensorError> {
        // Both registered contexts use directly accessible fake host backing.
        Ok(true)
    }

    /// # Safety
    /// The `Device::copy_after` contract: the `Device::copy` contract applies once every dependency
    /// has completed.
    unsafe fn copy_after(
        &self,
        (output, input): (&mut AllocationHandle, &AllocationHandle),
        (bytes, dependencies): (usize, &[Submission]),
    ) -> Result<KernelOutcome, TensorError> {
        if dependencies.is_empty() {
            // SAFETY: there is no uncompleted predecessor; ordinary copy contract applies.
            return unsafe { self.copy(output, input, bytes) };
        }

        let index = self.1.copies.fetch_add(1, Ordering::SeqCst);
        let job = Arc::clone(&self.1.jobs[index]);

        Raw {
            source: input.address(),
            destination: output.address(),
            bytes,
        }
        .launch(Arc::clone(&job), dependencies.to_vec());

        // SAFETY: exact copied span and dependency success gate every access;
        // completion owns final retirement and core attaches both allocation owners.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(output.device(), 3), index as u64),
                Finished(job),
                SubmissionResources::new(),
            )
        }))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.0.synchronize()
    }
}

const OTHER: train_station::runtime::DeviceIdentity = (FOREIGN).with_context("second");

fn runtime(
    control: &Arc<Control>,
    capable: bool,
) -> (Runtime, train_station::DeviceInstance, Arc<State>) {
    let state = Arc::new(State::default());

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = if capable {
        builder
            .register_device_backend(
                FOREIGN,
                Backend(Fake(Arc::clone(&state)), Arc::clone(control)),
            )
            .unwrap()
    } else {
        builder
            .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
            .unwrap()
    };

    builder
        .register_device_backend(
            OTHER,
            Backend(Fake(Arc::clone(&state)), Arc::clone(control)),
        )
        .unwrap();

    install::<false>(&mut builder, control);
    install::<true>(&mut builder, control);

    (builder.build().unwrap(), device, state)
}

fn install<const EFFECT: bool>(
    builder: &mut train_station::RuntimeBuilder,
    control: &Arc<Control>,
) {
    let identity = OperationIdentity {
        name: if EFFECT {
            "dependent-effect"
        } else {
            "dependent-copy"
        },
        version: "1.0.0",
    };

    builder
        .register_operation::<Chain<EFFECT>>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            input_arity: Arity::Exact(1),
            failure: FailureBehavior::ContentTotal,
            aliases: &[OutputAlias::Fresh],
            effects: if EFFECT {
                EffectSet::DEVICE_EFFECT
            } else {
                EffectSet::PURE
            },
        })
        .unwrap();

    control.alive_code.fetch_add(1, Ordering::SeqCst);
    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: identity.name,
                    version: "1.0.0",
                },
                priority: 0,
                provider: ProviderIdentity::of::<CopyKernel>("1.0.0"),
            },
            CopyKernel(Arc::clone(control)),
        )
        .unwrap();
}

fn input(runtime: &Runtime, device: &train_station::DeviceInstance) -> Tensor {
    runtime.enter(|| {
        Tensor::from_iter([1.0f32, -0.0, f32::from_bits(1), f32::INFINITY], &[4])
            .unwrap()
            .to_device(device)
            .unwrap()
    })
}

fn chain(source: &Tensor, index: usize) -> Tensor {
    source.apply(Chain::<false>(index)).unwrap()
}

#[test]
fn chain_submits_before_first_completion_and_observation_waits() {
    for compiled in [false, true] {
        let control = Control::new();
        let (runtime, device, state) = runtime(&control, true);
        let source = input(&runtime, &device);
        let first = chain(&source, 0);
        let second = chain(&first.reshape(&[2, 2]).unwrap().reshape(&[4]).unwrap(), 1);

        let output = if compiled {
            let artifact = second.executable().unwrap();
            drop(second);
            let output = artifact.run(&runtime, &[&first]).unwrap().remove(0);
            drop(artifact);
            output
        } else {
            second
        };

        let expected = source
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();

        let release = Arc::clone(&control);
        let observer = std::thread::spawn(move || {
            release.jobs[1].submitted.wait();
            assert!(!release.jobs[0].done.is_open());
            release.jobs[0].ready.wait();
            release.jobs[1].observed.wait();
            assert_eq!(release.alive_code.load(Ordering::SeqCst), 2);
            release.jobs[0].release.open();
        });

        assert_eq!(
            output
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
        );

        observer.join().unwrap();
        assert_eq!(control.calls.load(Ordering::SeqCst), 2);

        drop((first, output, source, runtime));
        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
        assert_eq!(control.alive_code.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn independent_work_transfer_and_final_owner_drop_keep_last_reader() {
    let control = Control::new();
    let (runtime, device, state) = runtime(&control, true);
    let other = *runtime.catalog().lookup_device(OTHER).unwrap();
    let source = input(&runtime, &device);
    let first = chain(&source, 0);
    let moved = first.to_device(&other).unwrap();

    control.jobs[96].submitted.wait();
    let second = chain(&source, 1);
    second.eval().unwrap();

    assert!(control.jobs[0].submitted.is_open());
    assert!(!control.jobs[0].done.is_open());
    assert!(!control.jobs[96].ready.is_open());

    drop((source, first, second, runtime));

    let release = Arc::clone(&control);
    let observer = std::thread::spawn(move || {
        release.jobs[96].observed.wait();
        assert_eq!(release.alive_code.load(Ordering::SeqCst), 2);
        release.jobs[0].release.open();
    });

    drop(moved);
    observer.join().unwrap();

    assert_eq!(control.alive_code.load(Ordering::SeqCst), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}

#[test]
fn absent_capability_and_effects_finish_before_the_next_launch() {
    for (capable, effect) in [(false, false), (true, true)] {
        let control = Control::new();
        let (runtime, device, _) = runtime(&control, capable);
        let source = input(&runtime, &device);
        let first = chain(&source, 0);

        let release = Arc::clone(&control);
        let observer = std::thread::spawn(move || {
            release.jobs[0].observed.wait();
            assert!(!release.jobs[1].submitted.is_open());
            release.jobs[0].release.open();
        });

        let output = if effect {
            first.apply(Chain::<true>(1)).unwrap()
        } else {
            chain(&first, 1)
        };

        output.eval().unwrap();
        assert!(control.jobs[0].done.is_open());
        assert!(control.jobs[1].done.is_open());

        // Effects are observed in apply, including a second independent invocation.
        if effect {
            source.apply(Chain::<true>(2)).unwrap();
            assert!(control.jobs[2].done.is_open());
        }

        observer.join().unwrap();
    }
}

#[test]
fn bounded_queue_applies_backpressure_before_launch65() {
    let control = Control::new();
    let (runtime, device, _) = runtime(&control, true);

    // Exercise device queue backpressure after the entire deferred chain is recorded.
    runtime.set_deferral_policy(train_station::runtime::DeferralPolicy::unbounded());
    let mut output = input(&runtime, &device);
    for index in 0..65 {
        output = chain(&output, index);
    }

    let release = Arc::clone(&control);
    let observer = std::thread::spawn(move || {
        release.jobs[63].submitted.wait();
        release.jobs[0].observed.wait();
        assert!(!release.jobs[64].submitted.is_open());
        release.jobs[0].release.open();
    });

    output.eval().unwrap();
    observer.join().unwrap();

    assert!(control.jobs[64].done.is_open());
    assert_eq!(control.calls.load(Ordering::SeqCst), 65);
}
