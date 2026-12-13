//! Peer route admission, exact encodings and bounded staging ownership.

mod direct;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use train_station::kernel::KernelOutcome;
use train_station::memory::{AllocationRequest, MemoryPolicy};
use train_station::runtime::{
    AllocationHandle, Completion, CpuExecutionOptions, CpuThreading, Device, EventId, MemoryKind,
    StreamId, Submission, SubmissionResources,
};
use train_station::{BuiltinCpuProvider, DeviceInstance, ErrorKind, Runtime, Tensor, TensorError};

use super::support::{FOREIGN, Fake, State};

const BITS: [u32; 16] = [
    0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
    0x7fc12345, 0xffc54321, 0x40000000, 0xc0000000, 7, 19, 31,
];

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct Options {
    direct: bool,
    shared: bool,
    refuse: bool,
    reject_pinned: bool,
    failure: Option<MemoryKind>,
}

#[derive(Debug)]
struct Provider {
    backing: Fake,
    device: OnceLock<DeviceInstance>,
    peer: OnceLock<DeviceInstance>,
    options: Options,
    pinned: AtomicUsize,
    downloads: AtomicUsize,
    uploads: AtomicUsize,
    peers: AtomicUsize,
    downloaded_to: AtomicUsize,
    uploaded_from: AtomicUsize,
    waits: Arc<AtomicUsize>,
}

impl Provider {
    fn new(options: Options) -> Self {
        Self {
            backing: Fake(Arc::new(State::default())),
            device: OnceLock::new(),
            peer: OnceLock::new(),
            options,
            pinned: AtomicUsize::new(0),
            downloads: AtomicUsize::new(0),
            uploads: AtomicUsize::new(0),
            peers: AtomicUsize::new(0),
            downloaded_to: AtomicUsize::new(0),
            uploaded_from: AtomicUsize::new(0),
            waits: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn assert_released(&self) {
        assert_eq!(
            self.backing.0.allocated.load(Ordering::SeqCst),
            self.backing.0.freed.load(Ordering::SeqCst)
        );
    }
}

struct Failed(Arc<AtomicUsize>);

// SAFETY: the delegated byte copy has finished before the event is created;
// neither callback accesses storage, and failure is terminal.
unsafe impl Completion for Failed {
    fn wait(&self) -> Result<(), TensorError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(TensorError::new(
            ErrorKind::Device,
            "terminal peer transfer failure",
        ))
    }

    fn is_complete(&self) -> bool {
        false
    }
}

// SAFETY: Fake owns exact host-backed allocations. Copy checks context and
// pinned eligibility before access and delegates exclusive bounded copying.
// Synthetic Submitted failures have already ended every access.
unsafe impl Device for Provider {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        assert_eq!(Some(&request.device()), self.device.get());

        if request.kind() == MemoryKind::PinnedHost {
            if self.options.reject_pinned {
                return Err(TensorError::new(
                    ErrorKind::Device,
                    "unsupported destination pinned staging",
                ));
            }

            self.pinned.fetch_add(1, Ordering::SeqCst);
        }

        self.backing.allocate(request)
    }

    /// # Safety
    /// The caller supplies exclusive output, initialized input and retained owners.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        let own = *self.device.get().unwrap();

        if destination.kind() == MemoryKind::PinnedHost {
            assert_eq!(destination.device(), own);
            assert_eq!(source.device(), own);
            self.downloads.fetch_add(1, Ordering::SeqCst);
            self.downloaded_to
                .store(destination.address().addr(), Ordering::SeqCst);
        } else if source.kind() == MemoryKind::PinnedHost {
            assert_eq!(destination.device(), own);
            assert!(source.device() == own || self.supports_staging_copy(source)?);
            self.uploads.fetch_add(1, Ordering::SeqCst);
            self.uploaded_from
                .store(source.address().addr(), Ordering::SeqCst);
        } else {
            assert_eq!(destination.device(), own);
            assert!(self.supports_peer_copy(source)?);
            self.peers.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: caller's initialized/exclusive spans and lifetimes are unchanged;
        // the fake backend checks capacities and completes all accesses now.
        unsafe { self.backing.copy(destination, source, bytes) }?.wait()?;

        if self.options.failure != Some(destination.kind()) {
            return Ok(KernelOutcome::Ready);
        }

        // SAFETY: the copy above is terminal, including this synthetic failure;
        // core owns the scoped handles until it consumes the returned completion.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                EventId::new(StreamId::new(own, 0), 1),
                Failed(Arc::clone(&self.waits)),
                SubmissionResources::new(),
            )
        }))
    }

    fn supports_peer_copy(&self, source: &AllocationHandle) -> Result<bool, TensorError> {
        Ok(self.options.direct && Some(&source.device()) == self.peer.get())
    }

    fn supports_staging_copy(&self, source: &AllocationHandle) -> Result<bool, TensorError> {
        if self.options.refuse {
            return Err(TensorError::new(
                ErrorKind::Device,
                "unsupported foreign staging pair",
            ));
        }
        Ok(self.options.shared
            && source.kind() == MemoryKind::PinnedHost
            && Some(&source.device()) == self.peer.get())
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

struct Fixture {
    runtime: Runtime,
    source: Arc<Provider>,
    target: Arc<Provider>,
}

impl Fixture {
    fn new(source: Options, target: Options) -> Self {
        let source = Arc::new(Provider::new(source));
        let target = Arc::new(Provider::new(target));

        let mut builder = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap())
            .install(BuiltinCpuProvider)
            .unwrap();

        let source_backend = Arc::clone(&source);
        let target_backend = Arc::clone(&target);
        let first = builder
            .register_shared_device_backend(FOREIGN, source_backend)
            .unwrap();
        let second = builder
            .register_shared_device_backend((FOREIGN).with_context("second"), target_backend)
            .unwrap();

        source.device.set(first).unwrap();
        source.peer.set(second).unwrap();
        target.device.set(second).unwrap();
        target.peer.set(first).unwrap();

        Self {
            runtime: builder.build().unwrap(),
            source,
            target,
        }
    }

    fn input(&self) -> Tensor {
        self.runtime.enter(|| {
            Tensor::from_iter(BITS.map(f32::from_bits), &[16])
                .unwrap()
                .to_device(self.source.device.get().unwrap())
                .unwrap()
        })
    }

    fn assert_released(&self) {
        assert_eq!(self.runtime.memory_stats().backing_charge(), 0);
        self.source.assert_released();
        self.target.assert_released();
    }
}

#[test]
fn peer_routes_preserve_encodings_and_charge_each_staging_owner() {
    for options in [
        Options {
            direct: true,
            ..Options::default()
        },
        Options {
            shared: true,
            ..Options::default()
        },
        Options::default(),
    ] {
        let fixture = Fixture::new(Options::default(), options);
        let input = fixture.input();
        assert_eq!(fixture.runtime.memory_stats().backing_charge(), 64);

        let output = input
            .to_device(fixture.target.device.get().unwrap())
            .unwrap();

        assert_eq!(fixture.runtime.memory_stats().backing_charge(), 2 * 64);
        assert_eq!(
            fixture.target.peers.load(Ordering::SeqCst),
            usize::from(options.direct)
        );
        assert_eq!(
            fixture.source.downloads.load(Ordering::SeqCst),
            usize::from(!options.direct)
        );
        assert_eq!(
            fixture.target.uploads.load(Ordering::SeqCst),
            usize::from(!options.direct)
        );
        assert_eq!(
            fixture.source.pinned.load(Ordering::SeqCst),
            1 + usize::from(!options.direct)
        );

        let bridged = !options.direct && !options.shared;
        assert_eq!(
            fixture.target.pinned.load(Ordering::SeqCst),
            usize::from(bridged)
        );

        if !options.direct {
            // Same address proves shared staging; distinct initialized buffers
            // require the single CPU bridge between the two counted DMA copies.
            assert_eq!(
                fixture.source.downloaded_to.load(Ordering::SeqCst)
                    == fixture.target.uploaded_from.load(Ordering::SeqCst),
                options.shared
            );
        }
        assert_eq!(fixture.runtime.memory_diagnostics().peak_charged, 3 * 64);

        drop(input);
        assert_eq!(
            output
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            BITS
        );

        drop(output);
        fixture.assert_released();
    }
}

#[test]
fn peer_registrations_sharing_one_backend_reuse_its_own_staging() {
    let state = Arc::new(State::default());
    let backend = Arc::new(Fake(Arc::clone(&state)));

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap();

    let first_backend = Arc::clone(&backend);
    let first = builder
        .register_shared_device_backend(FOREIGN, first_backend)
        .unwrap();
    let second = builder
        .register_shared_device_backend((FOREIGN).with_context("second"), backend)
        .unwrap();

    let runtime = builder.build().unwrap();

    let input = runtime.enter(|| {
        Tensor::from_iter(BITS.map(f32::from_bits), &[16])
            .unwrap()
            .to_device(&first)
            .unwrap()
    });

    let output = input.to_device(&second).unwrap();
    assert_eq!(state.launches.load(Ordering::SeqCst), 3);
    // Two device outputs and one pinned allocation for each transfer.
    assert_eq!(state.allocated.load(Ordering::SeqCst), 4);
    assert_eq!(runtime.memory_stats().backing_charge(), 2 * 64);
    drop(input);
    assert_eq!(
        output
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        BITS
    );

    drop(output);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}

#[test]
fn peer_bridge_reserves_both_buffers_before_dma_and_releases_source_before_upload() {
    let fixture = Fixture::new(Options::default(), Options::default());
    let input = fixture.input();

    fixture
        .runtime
        .set_memory_policy(MemoryPolicy::bounded(2 * 64, 0).unwrap());

    let error = input
        .to_device(fixture.target.device.get().unwrap())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Allocation);
    assert_eq!(fixture.source.downloads.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.target.uploads.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 64);
    fixture.target.assert_released();

    fixture
        .runtime
        .set_memory_policy(MemoryPolicy::bounded(3 * 64, 0).unwrap());
    let output = input
        .to_device(fixture.target.device.get().unwrap())
        .unwrap();

    assert_eq!(fixture.source.downloads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.target.uploads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 2 * 64);

    drop(input);
    assert_eq!(
        output
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        BITS
    );

    drop(output);
    fixture.assert_released();
}

#[test]
fn unsupported_peer_staging_is_refused_before_either_dma() {
    for options in [
        Options {
            refuse: true,
            ..Options::default()
        },
        Options {
            reject_pinned: true,
            ..Options::default()
        },
    ] {
        let fixture = Fixture::new(Options::default(), options);
        let input = fixture.input();

        let error = input
            .to_device(fixture.target.device.get().unwrap())
            .err()
            .unwrap();

        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(error.message().starts_with("unsupported"));
        assert_eq!(fixture.source.downloads.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.target.backing.0.launches.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.target.backing.0.allocated.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.runtime.memory_stats().backing_charge(), 64);

        drop(input);
        fixture.assert_released();

        fixture.runtime.enter(|| {
            let empty = Tensor::from_iter(std::iter::empty::<f32>(), &[0]).unwrap();
            let source = empty
                .to_device(fixture.source.device.get().unwrap())
                .unwrap();
            let output = source
                .to_device(fixture.target.device.get().unwrap())
                .unwrap();
            assert_eq!(output.shape(), &[0]);
        });
        fixture.assert_released();
    }
}

#[test]
fn submitted_peer_download_failure_never_uploads_or_replays() {
    let fixture = Fixture::new(
        Options {
            failure: Some(MemoryKind::PinnedHost),
            ..Options::default()
        },
        Options::default(),
    );
    let input = fixture.input();

    let error = input
        .to_device(fixture.target.device.get().unwrap())
        .err()
        .unwrap();

    assert_eq!(error.message(), "terminal peer transfer failure");
    assert_eq!(fixture.source.waits.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.source.downloads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.target.backing.0.launches.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 64);
    fixture.target.assert_released();

    drop(input);
    fixture.assert_released();
}

#[test]
fn submitted_peer_upload_failure_retains_owners_and_never_replays() {
    let fixture = Fixture::new(
        Options::default(),
        Options {
            failure: Some(MemoryKind::Device),
            ..Options::default()
        },
    );
    let input = fixture.input();
    let output = input
        .to_device(fixture.target.device.get().unwrap())
        .unwrap();

    drop(input);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 3 * 64);
    assert_eq!(fixture.target.waits.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.target.backing.0.freed.load(Ordering::SeqCst), 0);

    for _ in 0..2 {
        assert_eq!(
            output.eval().err().unwrap().message(),
            "terminal peer transfer failure"
        );
    }

    assert_eq!(fixture.source.downloads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.target.uploads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.target.waits.load(Ordering::SeqCst), 1);

    drop(output);
    fixture.assert_released();
}
