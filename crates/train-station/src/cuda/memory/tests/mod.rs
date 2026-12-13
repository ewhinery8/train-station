//! Native release faults at the driver-call seam, including ambiguous success.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use crate::cuda::CudaProvider;
use crate::cuda::context::{RELEASE_CONTEXT_FAILURE, RELEASE_FREE_FAILURE};
use crate::cuda::ffi;
use crate::cuda::memory::Backend;
use crate::kernel::KernelOutcome;
use crate::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use crate::runtime::{AllocationHandle, Device, MemoryKind};
use crate::{BuiltinCpuProvider, Runtime, TensorError};

#[derive(Debug)]
struct CloningBackend {
    backend: Arc<Backend>,
    captured: SyncSender<AllocationHandle>,
}

// SAFETY: delegates allocation to CUDA unchanged and retains only an ordinary
// original handle clone. This fixture never submits work or grants extra access.
unsafe impl Device for CloningBackend {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        let handle = self.backend.allocate(request)?;
        self.captured.try_send(handle.clone()).unwrap();
        Ok(handle)
    }

    /// # Safety
    /// The caller's copy preconditions apply; this fixture refuses before access.
    unsafe fn copy(
        &self,
        _destination: &mut AllocationHandle,
        _source: &AllocationHandle,
        _bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        Err(crate::cuda::error("allocation-only release fixture"))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.backend.synchronize()
    }
}

struct Fixture {
    provider: CudaProvider,
    runtime: Runtime,
    backend: Arc<dyn Device>,
    captured: Receiver<AllocationHandle>,
    request: AllocationRequest,
}

impl Fixture {
    fn new() -> Self {
        let provider = CudaProvider::try_new(0, "release-failures").unwrap();

        let mut builder = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .memory_policy(
                MemoryPolicy::bounded(4096, 4096)
                    .unwrap()
                    .with_retention(RetentionMode::Fixed),
            );

        let backend = Arc::new(Backend::new(Arc::clone(&provider.context)));
        let (sender, captured) = sync_channel(1);
        let observed = Arc::new(CloningBackend {
            backend: Arc::clone(&backend),
            captured: sender,
        });

        let device = builder
            .register_shared_device_backend(
                provider.identity(),
                Arc::clone(&observed) as Arc<dyn Device>,
            )
            .unwrap();
        backend.bind(device);

        Self {
            provider,
            runtime: builder.build().unwrap(),
            backend: Arc::clone(&observed) as Arc<dyn Device>,
            captured,
            request: AllocationRequest {
                bytes: 64,
                alignment: 64,
                device,
                kind: MemoryKind::Device,
            },
        }
    }

    fn frame(&self, kind: MemoryKind) -> DeviceFrame {
        let (frame, sibling) = self.frame_with_clone(kind);
        drop(sibling);
        frame
    }

    fn frame_with_clone(&self, kind: MemoryKind) -> (DeviceFrame, AllocationHandle) {
        let frame = DeviceFrame::acquire(
            self.runtime.pool(),
            &self.backend,
            &[AllocationRequest {
                kind,
                ..self.request
            }],
        )
        .unwrap();
        let sibling = self.captured.try_recv().unwrap();
        (frame, sibling)
    }

    fn free_calls(&self) -> usize {
        self.provider.context.free_calls.load(Ordering::SeqCst)
    }

    fn healthy(&self, outstanding_charge: usize) {
        let calls = self.free_calls();
        let released = self.provider.context.releases.load(Ordering::SeqCst);

        let (frame, sibling) = self.frame_with_clone(MemoryKind::Device);
        drop(frame);
        assert_eq!(self.runtime.trim_memory(), 0);
        assert_eq!(self.free_calls(), calls);
        assert_eq!(
            self.runtime.memory_stats().backing_charge(),
            outstanding_charge + 64
        );

        std::thread::spawn(move || drop(sibling)).join().unwrap();
        assert_eq!(
            self.runtime.memory_stats().backing_charge(),
            outstanding_charge
        );
        assert_eq!(self.free_calls(), calls + 1);
        assert_eq!(
            self.provider.context.releases.load(Ordering::SeqCst),
            released + 1
        );

        assert_eq!(self.runtime.trim_memory(), 0);
    }

    fn fail_free(&self, kind: MemoryKind, status: i32) {
        let (frame, sibling) = self.frame_with_clone(kind);
        let address = sibling.address().addr();
        let calls = self.free_calls();
        let failures = self.provider.unconfirmed_release_count();

        drop(frame);
        assert_eq!(self.runtime.trim_memory(), 0);

        RELEASE_FREE_FAILURE.with(|fault| fault.set(status));
        drop(sibling);

        assert_eq!(self.free_calls(), calls + 1);
        assert_eq!(self.provider.unconfirmed_release_count(), failures + 1);

        if failures < 8 {
            let failure = self.provider.release_failures()[failures];
            assert_eq!(
                (
                    failure.address(),
                    failure.bytes(),
                    failure.kind(),
                    failure.status()
                ),
                (address, 64, kind, status)
            );
            assert_eq!(
                failure.operation(),
                if kind == MemoryKind::PinnedHost {
                    "cuMemFreeHost"
                } else {
                    "cuMemFree_v2"
                }
            );
        }

        assert_eq!(self.runtime.trim_memory(), 0);
        assert_eq!(
            self.free_calls(),
            calls + 1,
            "ambiguous free is never retried"
        );
    }
}

#[test]
fn backing_release_reports_context_and_free_failures() {
    let fixture = Fixture::new();
    fixture.healthy(0);

    let frame = fixture.frame(MemoryKind::Device);
    let address = frame.allocation(0).unwrap().address() as u64;
    let calls = fixture.free_calls();
    drop(frame);

    RELEASE_CONTEXT_FAILURE.with(|fault| fault.set(201));
    assert_eq!(fixture.runtime.trim_memory(), 0);
    assert_eq!(
        fixture.free_calls(),
        calls,
        "entry failure must not call free"
    );

    let failure = fixture.provider.release_failures()[0];
    assert_eq!(
        (
            failure.operation(),
            failure.status(),
            failure.address(),
            failure.bytes(),
            failure.kind()
        ),
        (
            "cuCtxPushCurrent_v2",
            201,
            address as usize,
            64,
            MemoryKind::Device
        )
    );

    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 64);
    assert_eq!(fixture.runtime.trim_memory(), 0);
    assert_eq!(fixture.free_calls(), calls);

    // Only the test knows the injected entry failed before touching the driver.
    // Destroy that still-live fixture allocation; production never retries it.
    {
        let _current = fixture.provider.context.enter().unwrap();
        // SAFETY: the seam skipped the physical free, and every handle is gone.
        assert_eq!(unsafe { ffi::cuMemFree_v2(address) }, 0);
    }

    for (kind, status) in [
        (MemoryKind::PinnedHost, 700),
        (MemoryKind::Device, 719),
        (MemoryKind::Managed, 702),
    ] {
        fixture.fail_free(kind, status);
    }
    assert_eq!(fixture.provider.unconfirmed_release_count(), 4);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 256);
    fixture.healthy(256);

    for _ in 0..9 {
        fixture.fail_free(MemoryKind::Device, 700);
    }

    assert_eq!(fixture.provider.release_failures().len(), 8);
    let diagnostic = format!("{:?}", fixture.provider);
    assert!(diagnostic.contains("quarantined: true"));
    assert!(
        diagnostic.len() < 8192,
        "bounded context diagnostics stay printable"
    );
    assert_eq!(fixture.provider.unconfirmed_release_count(), 13);
    assert_eq!(fixture.provider.unconfirmed_release_bytes(), 13 * 64);
    assert_eq!(fixture.runtime.memory_stats().backing_charge(), 13 * 64);
    fixture.healthy(13 * 64);

    let context = Arc::downgrade(&fixture.provider.context);
    drop(fixture);
    assert_eq!(
        context.strong_count(),
        1,
        "one context quarantine, even after saturation"
    );
}
