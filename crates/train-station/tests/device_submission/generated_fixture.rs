//! Fixtures of the generated-device-entry tests: host-backed fake add/mul kernels, a drop- and
//! run-counting `DeviceEntry` for the strict chain `(x + y) * z`, and a generator with
//! injectable decline, error and raw-`device_native` modes.
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use train_station::kernel::{
    Kernel, KernelCall, KernelConfiguration, KernelIdentity, KernelOutcome, KernelSignature,
    KernelSpec, ResourceRequirements,
};
use train_station::operation::OperationIdentity;
use train_station::ops::{Add, Mul};
use train_station::plan::{
    DeviceEntry, Dimension, Executable, Fusion, Generation, GenerationRequest, Generator,
    GeneratorIdentity, GeneratorSpec,
};
use train_station::runtime::{
    Completion, CpuExecutionOptions, CpuExecutor, CpuThreading, EventId, ProviderIdentity,
    StreamId, Submission, SubmissionResources, TuningPolicy,
};
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor, TensorError};

use super::generated_schedules::schedules;
use super::support::{FOREIGN, Fake, State};

pub const IDENTITY: GeneratorIdentity = GeneratorIdentity {
    name: "fake_device_chain",
    version: "1.0.0",
};

/// What the generator does for a recognized or any region.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Build = 0,
    Decline = 1,
    Fail = 2,
    /// Calls `device_native` on every region, recording the outcome.
    Raw = 3,
}

#[derive(Debug, Default)]
pub struct Probe {
    pub generated: AtomicUsize,
    pub runs: AtomicUsize,
    pub dropped: AtomicUsize,
    pub waits: AtomicUsize,
    pub kernel_calls: AtomicUsize,
    pub ordinal: AtomicU8,
    pub mode: AtomicU8,
    pub fail_run: AtomicBool,
    pub fail_wait: AtomicBool,
    pub code_bytes: AtomicUsize,
    /// `device_native` calls refused with a catalog error (raw mode).
    pub refused: AtomicUsize,
    /// `device_native` calls that built an executable (raw mode).
    pub built: AtomicUsize,
    /// Minimum admitted output extent of each schedule, frozen at generation.
    pub minimums: [AtomicUsize; 4],
    pub resources: [OnceLock<ResourceRequirements>; 4],
    /// The generated artifact, without retaining its entry through a cycle.
    pub executable: OnceLock<Weak<Executable>>,
    /// Schedules the entry lists (zero means one implicit opaque schedule).
    pub schedules: AtomicUsize,
    /// Runs of each schedule ordinal.
    pub ordinal_runs: [AtomicUsize; 4],
    /// Host sleep of one run of each schedule, in microseconds: scripted cost.
    pub sleep_micros: [AtomicU64; 4],
    /// Host sleep of one fake add or mul kernel run: the unfused source's cost.
    pub binary_micros: AtomicU64,
    /// Schedule ordinal plus one whose runs write a wrong bit (0: none).
    pub corrupt: AtomicU8,
    /// Second word of the entry's target key.
    pub driver: AtomicU64,
}

impl Probe {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            code_bytes: AtomicUsize::new(4096),
            schedules: AtomicUsize::new(1),
            driver: AtomicU64::new(1),
            ..Self::default()
        })
    }

    pub fn set(&self, mode: Mode) {
        self.mode.store(mode as u8, Ordering::SeqCst);
    }

    fn mode(&self) -> Mode {
        match self.mode.load(Ordering::SeqCst) {
            1 => Mode::Decline,
            2 => Mode::Fail,
            3 => Mode::Raw,
            _ => Mode::Build,
        }
    }

    pub fn count(&self, counter: impl Fn(&Self) -> &AtomicUsize) -> usize {
        counter(self).load(Ordering::SeqCst)
    }
}

thread_local! {
    /// Runs on the owner thread inside the entry's completion wait: the pending window.
    pub static PENDING: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

struct Held(Arc<Probe>);
// SAFETY: the fake launch computed its outputs on the calling thread before returning, so
// this completion has no outstanding access; it only counts the wait and may fail it.
unsafe impl Completion for Held {
    fn wait(&self) -> Result<(), TensorError> {
        self.0.waits.fetch_add(1, Ordering::SeqCst);

        if let Some(window) = PENDING.with(|slot| slot.borrow_mut().take()) {
            window();
        }

        if self.0.fail_wait.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "injected post-launch device failure",
            ));
        }

        Ok(())
    }

    fn is_complete(&self) -> bool {
        self.0.waits.load(Ordering::SeqCst) != 0
    }
}

/// Host-backed contiguous equal-shape F32 add (`MUL = false`) or mul.
pub struct FakeBinary<const MUL: bool>(pub Arc<Probe>);
// SAFETY: fake-context allocations are host memory; both inputs are read and the fresh
// output written within their equal, checked element counts before returning `Ready`.
unsafe impl<const MUL: bool> Kernel for FakeBinary<MUL> {
    type Attributes = ();
    const CPU_ONLY: bool = false;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature.inputs.len() == 2
            && signature.outputs.len() == 1
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.device == FOREIGN
                        && spec.dtype == F32_DTYPE.identity()
                        && spec.layout.is_contiguous()
                })
            && signature.inputs[0].shape() == signature.inputs[1].shape()
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.0.kernel_calls.fetch_add(1, Ordering::SeqCst);
        let nap = self.0.binary_micros.load(Ordering::SeqCst);

        if nap != 0 {
            std::thread::sleep(std::time::Duration::from_micros(nap));
        }

        let count = call.outputs()[0].spec().layout.numel();
        let at = |index: usize| {
            call.inputs()[index]
                .as_ptr()
                .wrapping_add(call.inputs()[index].spec().layout.byte_offset())
                .cast::<f32>()
        };

        let (left, right) = (at(0), at(1));
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for index in 0..count {
            // SAFETY: `count` elements of both host-backed inputs and the fresh output.
            unsafe {
                let (first, second) = (
                    left.add(index).read_unaligned(),
                    right.add(index).read_unaligned(),
                );
                output.add(index).write_unaligned(if MUL {
                    first * second
                } else {
                    first + second
                });
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

/// `(x + y) * z` over equal contiguous host-backed spans; counts its runs and its drop.
#[derive(Debug)]
pub struct ChainEntry {
    pub probe: Arc<Probe>,
    pub configurations: Vec<KernelConfiguration>,
    minimums: [usize; 4],
}

impl Drop for ChainEntry {
    fn drop(&mut self) {
        self.probe.dropped.fetch_add(1, Ordering::SeqCst);
    }
}
// SAFETY: reads the three inputs and writes the fresh output within their equal checked
// element counts, each element as two separately rounded operations (no contraction); the
// completion covers all (already finished) access, and an error starts no access.
unsafe impl DeviceEntry for ChainEntry {
    fn run(&self, mut call: KernelCall<'_>, ordinal: u8) -> Result<KernelOutcome, TensorError> {
        let run = self.probe.runs.fetch_add(1, Ordering::SeqCst);
        self.probe.ordinal.store(ordinal, Ordering::SeqCst);

        if let Some(runs) = self.probe.ordinal_runs.get(usize::from(ordinal)) {
            runs.fetch_add(1, Ordering::SeqCst);
        }

        let nap = self.probe.sleep_micros[usize::from(ordinal) & 3].load(Ordering::SeqCst);
        if nap != 0 {
            std::thread::sleep(std::time::Duration::from_micros(nap));
        }

        if self.probe.fail_run.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "injected device entry failure",
            ));
        }

        let count = call.outputs()[0].spec().layout.numel();
        let at = |index: usize| {
            call.inputs()[index]
                .as_ptr()
                .wrapping_add(call.inputs()[index].spec().layout.byte_offset())
                .cast::<f32>()
        };

        let (x, y, z) = (at(0), at(1), at(2));
        let output = call.outputs()[0].as_mut_ptr().cast::<f32>();

        for index in 0..count {
            // SAFETY: `count` elements of three host-backed inputs and the fresh output.
            unsafe {
                let sum = x.add(index).read_unaligned() + y.add(index).read_unaligned();
                output
                    .add(index)
                    .write_unaligned(sum * z.add(index).read_unaligned());
            }
        }

        if self.probe.corrupt.load(Ordering::SeqCst) == ordinal + 1 && count > 0 {
            // SAFETY: the first element of the fresh output, written above.
            unsafe {
                let first = output.cast::<u32>();
                first.write_unaligned(first.read_unaligned() ^ 1);
            }
        }

        let device = call.device().expect("bound device");
        // SAFETY: the loop above finished every access, so the completion covers them all.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(device, 0), run as u64 + 1),
                Held(Arc::clone(&self.probe)),
                SubmissionResources::new(),
            )
        }))
    }

    fn configurations(&self) -> &[KernelConfiguration] {
        &self.configurations
    }

    fn admits(&self, ordinal: u8, elements: usize) -> bool {
        let ordinal = usize::from(ordinal);
        ordinal < self.configurations.len().max(1) && elements >= self.minimums[ordinal]
    }

    fn code_bytes(&self) -> usize {
        self.probe.code_bytes.load(Ordering::SeqCst)
    }

    fn target_key(&self) -> [u64; 2] {
        [75, self.probe.driver.load(Ordering::SeqCst)]
    }
}

pub struct Chainer(pub Arc<Probe>);
impl Generator for Chainer {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        self.0.generated.fetch_add(1, Ordering::SeqCst);

        let entry = || ChainEntry {
            probe: Arc::clone(&self.0),
            configurations: schedules(self.0.schedules.load(Ordering::SeqCst), &self.0.resources),
            minimums: std::array::from_fn(|index| self.0.minimums[index].load(Ordering::SeqCst)),
        };

        let generated = match self.0.mode() {
            Mode::Decline => Ok(Generation::Declined("injected decline")),
            Mode::Fail => Err(TensorError::new(
                ErrorKind::Execution,
                "injected generation failure",
            )),
            Mode::Raw => {
                let built = request.device_native(entry());
                match &built {
                    Ok(_) => self.0.built.fetch_add(1, Ordering::SeqCst),
                    Err(error) if error.kind() == ErrorKind::Catalog => {
                        self.0.refused.fetch_add(1, Ordering::SeqCst)
                    }
                    Err(_) => 0,
                };
                built.map(Generation::Built)
            }
            Mode::Build => {
                let names: Vec<_> = request
                    .region()
                    .nodes()
                    .iter()
                    .map(|node| node.identity().name)
                    .collect();

                if names != ["add", "mul"] || request.region().inputs().len() != 3 {
                    return Ok(Generation::Declined("not the fake chain"));
                }

                request.device_native(entry()).map(Generation::Built)
            }
        };

        if let Ok(Generation::Built(executable)) = &generated {
            self.0.executable.set(Arc::downgrade(executable)).ok();
        }

        generated
    }
}

pub struct Fixture {
    pub runtime: Runtime,
    pub device: train_station::DeviceInstance,
    pub probe: Arc<Probe>,
    pub executor: Arc<CpuExecutor>,
    pub state: Arc<State>,
}

pub fn fixture(cache_entries: usize) -> Fixture {
    tuned_fixture(cache_entries, 1, None)
}

/// A fixture whose entry lists `schedules` schedules, on a runtime with `policy` when given.
pub fn tuned_fixture(
    cache_entries: usize,
    schedules: usize,
    policy: Option<TuningPolicy>,
) -> Fixture {
    let probe = Probe::new();
    probe.schedules.store(schedules, Ordering::SeqCst);

    let options = CpuExecutionOptions::new()
        .with_max_workers(1)
        .with_threading(CpuThreading::CallerOnly);
    let executor = Arc::new(CpuExecutor::try_new(options.clone()).unwrap());
    let state = Arc::new(State::default());

    let mut builder = Runtime::builder()
        .cpu_executor(Arc::clone(&executor))
        .cpu_execution(options)
        .tuning(policy.unwrap_or_default())
        .dispatch_trace_limit(256)
        .plan_cache_limit(cache_entries, 8 * 1024 * 1024)
        .install(BuiltinCpuProvider)
        .unwrap();
    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
        .unwrap();

    for (name, mul) in [("add", false), ("mul", true)] {
        let operation = OperationIdentity {
            name,
            version: "1.0.0",
        };

        let spec = |provider| KernelSpec {
            operation,
            identity: KernelIdentity {
                name: if mul {
                    "fake-device-mul"
                } else {
                    "fake-device-add"
                },
                version: "1.0.0",
            },
            priority: 1_000_000,
            provider,
        };

        if mul {
            builder
                .register_kernel(
                    spec(
                        ProviderIdentity::of::<FakeBinary<true>>("1.0.0")
                            .with_portable_name("train-station-tests::fake-device-mul"),
                    ),
                    FakeBinary::<true>(Arc::clone(&probe)),
                )
                .unwrap();
        } else {
            builder
                .register_kernel(
                    spec(
                        ProviderIdentity::of::<FakeBinary<false>>("1.0.0")
                            .with_portable_name("train-station-tests::fake-device-add"),
                    ),
                    FakeBinary::<false>(Arc::clone(&probe)),
                )
                .unwrap();
        }
    }

    builder
        .register_generator(
            GeneratorSpec {
                identity: IDENTITY,
                provider: ProviderIdentity::of::<Chainer>("1.0.0")
                    .with_portable_name("train-station-tests::fake-device-chain"),
                priority: 500,
            },
            Chainer(Arc::clone(&probe)),
        )
        .unwrap();

    Fixture {
        runtime: builder.build().unwrap(),
        device,
        probe,
        executor,
        state,
    }
}

/// `(x + y) * z` over F32 vectors of one runtime-labelled extent on the fake device.
pub fn chain(
    runtime: &Runtime,
    device: train_station::runtime::DeviceIdentity,
    escape: bool,
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let slots: Vec<_> = (0..3)
        .map(|_| {
            builder
                .input_dimensions((F32_DTYPE.identity(), device), &[Dimension::Runtime(0)])
                .unwrap()
        })
        .collect();

    let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, slots[2]]).unwrap()[0];

    if escape {
        builder.finish(&[sum, product]).unwrap()
    } else {
        builder.finish(&[product]).unwrap()
    }
}

/// Deterministic F32 values including signed zeros, subnormals, infinities and a NaN.
pub fn values(count: usize, salt: usize) -> Vec<f32> {
    const SPECIAL: [u32; 8] = [
        0x8000_0000,
        0x0000_0001,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x3f80_0000,
        0xc000_0000,
        0x0080_0000,
    ];

    (0..count)
        .map(|index| {
            if (index + salt).is_multiple_of(5) {
                f32::from_bits(SPECIAL[(index * 3 + salt) % SPECIAL.len()])
            } else {
                (index as f32 + salt as f32) * 0.37 - 4.0
            }
        })
        .collect()
}

pub fn on(device: &train_station::DeviceInstance, values: &[f32]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), &[values.len()])
        .unwrap()
        .to_device(device)
        .unwrap()
}

pub fn bits(runtime: &Runtime, tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_device(runtime.cpu_device().unwrap())
        .unwrap()
        .host_read::<f32>()
        .unwrap()
        .as_ref()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// The ordinary unfused device composition, evaluated through the fake add and mul kernels.
pub fn unfused(runtime: &Runtime, [x, y, z]: [&Tensor; 3]) -> Vec<u32> {
    bits(runtime, &x.add(y).unwrap().mul(z).unwrap())
}
