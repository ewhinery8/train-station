//! Physical release belongs to the issuing backing owner, on every retirement path.

use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Weak};

use train_station::kernel::KernelOutcome;
use train_station::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use train_station::runtime::{
    AllocationHandle, CpuDevice, Device, DeviceMemory, EventId, MemoryKind, ReleaseConfirmation,
    StreamId, Submission, SubmissionResources,
};
use train_station::{ErrorKind, Runtime, TensorError};

use super::support::{FOREIGN, Finished, State};

#[derive(Debug, Default)]
struct Counts {
    allocated: AtomicUsize,
    freed: AtomicUsize,
    consumed: AtomicUsize,
}

#[derive(Debug)]
struct Context(Arc<Counts>);

impl Context {
    /// # Safety
    /// The pointer and layout describe one live allocation issued by this context,
    /// and every access and other owner has ended.
    unsafe fn release(&self, pointer: NonNull<u8>, layout: Layout) {
        // SAFETY: the backing destructor supplies its original allocation exactly once.
        unsafe { dealloc(pointer.as_ptr(), layout) };
        self.0.freed.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct Backing {
    pointer: NonNull<u8>,
    layout: Layout,
    context: Arc<Context>,
    release: Option<(ReleaseConfirmation, bool)>,
}

// SAFETY: the unique allocation can move; shared handles grant no mutation.
unsafe impl Send for Backing {}
// SAFETY: no safe access exposes bytes; writes require exclusive device access.
unsafe impl Sync for Backing {}
// SAFETY: original extent, alignment and context survive until last-owner drop.
unsafe impl DeviceMemory for Backing {
    fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }

    fn release_confirmation(&self) -> Option<ReleaseConfirmation> {
        self.release
            .as_ref()
            .map(|(confirmation, _)| confirmation.clone())
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: this is the unique physical owner; retained handles and last
        // access have ended, and the issuing context is still owned here.
        unsafe { self.context.release(self.pointer, self.layout) };

        if let Some((confirmation, true)) = &self.release {
            confirmation.confirm();
        }
    }
}

#[derive(Debug)]
struct CountingDevice {
    context: Arc<Context>,
    mismatched_request: bool,
    release_confirmed: Option<bool>,
    captured: Option<SyncSender<AllocationHandle>>,
}

// SAFETY: allocations are independent and retain their original context. This
// allocation-only backend refuses copies before access. The fault-injection
// mode returns a valid pinned handle instead of the requested device kind;
// core rejects that metadata mismatch before publishing or accessing it.
unsafe impl Device for CountingDevice {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        let mut actual = *request;
        if self.mismatched_request {
            actual = actual.with_kind(MemoryKind::PinnedHost);
        }

        let layout = Layout::from_size_align(actual.bytes(), actual.alignment()).unwrap();
        // SAFETY: fixture requests are nonzero valid layouts; Backing takes ownership.
        let pointer = NonNull::new(unsafe { alloc(layout) }).unwrap();
        self.context.0.allocated.fetch_add(1, Ordering::SeqCst);

        // SAFETY: the handle truthfully describes its actual backing, including
        // the injected kind; rejection never relies on an invalid address.
        let handle = unsafe {
            AllocationHandle::new(
                actual,
                Backing {
                    pointer,
                    layout,
                    context: Arc::clone(&self.context),
                    release: self
                        .release_confirmed
                        .map(|confirmed| (ReleaseConfirmation::new(), confirmed)),
                },
            )
        };

        if let Some(captured) = &self.captured {
            captured.try_send(handle.clone()).unwrap();
        }

        Ok(handle)
    }

    fn deallocate(&self, handle: AllocationHandle) {
        self.context.0.consumed.fetch_add(1, Ordering::SeqCst);
        drop(handle);
    }

    /// # Safety
    /// The caller's copy preconditions apply; this backend always refuses before access.
    unsafe fn copy(
        &self,
        _destination: &mut AllocationHandle,
        _source: &AllocationHandle,
        _bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        Err(TensorError::new(
            ErrorKind::Device,
            "allocation-only fixture",
        ))
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        Ok(())
    }
}

fn backend(counts: &Arc<Counts>, mismatched_request: bool) -> Arc<dyn Device> {
    Arc::new(CountingDevice {
        context: Arc::new(Context(Arc::clone(counts))),
        mismatched_request,
        release_confirmed: None,
        captured: None,
    })
}

fn runtime(backend: &Arc<dyn Device>) -> (Runtime, AllocationRequest) {
    let policy = MemoryPolicy::bounded(64, 64)
        .unwrap()
        .with_retention(RetentionMode::Fixed);
    let mut builder = Runtime::builder().memory_policy(policy);
    let device = builder
        .register_shared_device_backend(FOREIGN, Arc::clone(backend))
        .unwrap();
    let runtime = builder.build().unwrap();
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    (runtime, request)
}

fn explicit_consumption_and_cross_thread_drop() {
    let counts = Arc::new(Counts::default());
    let issuer = backend(&counts, false);
    let (runtime, request) = runtime(&issuer);
    let handle = issuer.allocate(&request).unwrap();
    let sibling = handle.clone();
    let other_counts = Arc::new(Counts::default());
    let other = backend(&other_counts, false);

    other.deallocate(handle);
    assert_eq!(other_counts.consumed.load(Ordering::SeqCst), 1);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 0);
    // The default convenience method consumes one more reference too.
    CpuDevice.deallocate(sibling.clone());
    assert_eq!(counts.freed.load(Ordering::SeqCst), 0);
    let context = Arc::downgrade(&issuer);
    drop((issuer, runtime, other));
    assert!(context.upgrade().is_none(), "registering backend is gone");

    let observed = Arc::clone(&counts);
    std::thread::spawn(move || {
        assert_eq!(observed.freed.load(Ordering::SeqCst), 0);
        drop(sibling);
        assert_eq!(observed.freed.load(Ordering::SeqCst), 1);
    })
    .join()
    .unwrap();
    assert_eq!(counts.allocated.load(Ordering::SeqCst), 1);
    assert_eq!(counts.consumed.load(Ordering::SeqCst), 0);
    assert_eq!(other_counts.allocated.load(Ordering::SeqCst), 0);
    assert_eq!(other_counts.freed.load(Ordering::SeqCst), 0);
}

fn failed_validation_releases_the_unpublished_owner() {
    let counts = Arc::new(Counts::default());
    let issuer = backend(&counts, true);
    let (runtime, request) = runtime(&issuer);

    let error = DeviceFrame::acquire(runtime.pool(), &issuer, &[request])
        .err()
        .unwrap();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(counts.allocated.load(Ordering::SeqCst), 1);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
    assert_eq!(counts.consumed.load(Ordering::SeqCst), 0);

    drop((runtime, issuer));
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
}

fn cached_eviction_and_shutdown_release_the_original_owner() {
    let counts = Arc::new(Counts::default());
    let issuer = backend(&counts, false);
    let (runtime, request) = runtime(&issuer);
    let frame = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).unwrap();
    drop(frame);
    assert_eq!(runtime.memory_stats().cached_charge(), 64);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 0);
    assert_eq!(runtime.trim_memory(), 64);
    assert_eq!(runtime.trim_memory(), 0);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);

    let frame = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).unwrap();
    drop(frame);
    assert_eq!(runtime.memory_stats().cached_charge(), 64);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);

    drop((runtime, issuer));
    assert_eq!(counts.allocated.load(Ordering::SeqCst), 2);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 2);
    assert_eq!(counts.consumed.load(Ordering::SeqCst), 0);
}

fn delayed_access_outlives_runtime_shutdown(fail: bool) {
    let counts = Arc::new(Counts::default());
    let context = Arc::new(Context(Arc::clone(&counts)));
    let original: Weak<Context> = Arc::downgrade(&context);
    let issuer: Arc<dyn Device> = Arc::new(CountingDevice {
        context,
        mismatched_request: false,
        release_confirmed: None,
        captured: None,
    });
    let (runtime, request) = runtime(&issuer);
    let frame = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).unwrap();
    let handle = frame.allocation(0).unwrap().clone();

    // SAFETY: freshly acquired exclusive scratch; the byte precedes every reader.
    unsafe { handle.address().write(73) };

    let state = Arc::new(State::default());
    state.fail.store(fail, Ordering::Release);
    let mut resources = SubmissionResources::new();
    resources.retain(frame);

    // SAFETY: the worker below owns its access handle and opens retired only
    // after its actual last read. Resources own no submission backlink.
    let submission = unsafe {
        Submission::new(
            EventId::new(StreamId::new(request.device(), 0), 1),
            Finished(Arc::clone(&state)),
            resources,
        )
    };

    drop((runtime, issuer));
    assert!(
        original.upgrade().is_some(),
        "backing retains issuing context"
    );
    assert_eq!(counts.freed.load(Ordering::SeqCst), 0);

    let control = Arc::clone(&state);
    let observed = Arc::clone(&counts);
    let reader = std::thread::spawn(move || {
        control.observation.wait();
        assert_eq!(observed.freed.load(Ordering::SeqCst), 0);
        // SAFETY: retained handle covers the initialized byte; no writer remains.
        assert_eq!(unsafe { handle.address().read() }, 73);
        drop(handle);
        assert_eq!(observed.freed.load(Ordering::SeqCst), 0);
        control.retired.open();
    });

    let result = submission.wait();
    assert_eq!(result.is_err(), fail);
    if let Err(error) = result {
        assert_eq!(error.kind(), ErrorKind::Execution);
    }

    reader.join().unwrap();
    assert!(original.upgrade().is_none());
    assert_eq!(counts.allocated.load(Ordering::SeqCst), 1);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
    assert_eq!(counts.consumed.load(Ordering::SeqCst), 0);

    drop(submission);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
}

#[test]
fn device_backing_releases_once_through_issuing_owner() {
    explicit_consumption_and_cross_thread_drop();
    failed_validation_releases_the_unpublished_owner();
    cached_eviction_and_shutdown_release_the_original_owner();
    for fail in [false, true] {
        delayed_access_outlives_runtime_shutdown(fail);
    }
}

fn fallible_backend(
    counts: &Arc<Counts>,
    mismatched_request: bool,
    confirmed: bool,
) -> (Arc<dyn Device>, Receiver<AllocationHandle>) {
    let (sender, captured) = sync_channel(1);

    let backend = Arc::new(CountingDevice {
        context: Arc::new(Context(Arc::clone(counts))),
        mismatched_request,
        release_confirmed: Some(confirmed),
        captured: Some(sender),
    });

    (backend, captured)
}

#[test]
fn device_charge_follows_confirmed_last_owner_release() {
    let counts = Arc::new(Counts::default());
    let (issuer, captured) = fallible_backend(&counts, false, true);
    let (runtime, request) = runtime(&issuer);
    let frame = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).unwrap();
    let sibling = captured.try_recv().unwrap();
    drop(frame);

    assert_eq!(
        runtime.trim_memory(),
        0,
        "cloned backing is still physically live"
    );
    assert_eq!(runtime.memory_stats().cached_charge(), 0);
    assert_eq!(runtime.memory_stats().installed_backing(), 64);
    assert_eq!(runtime.memory_stats().backing_charge(), 64);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 0);
    assert!(DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).is_err());

    std::thread::spawn(move || drop(sibling)).join().unwrap();
    assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.memory_stats().installed_backing(), 0);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);

    let healthy = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).unwrap();
    drop(captured.try_recv().unwrap());
    drop(healthy);

    assert_eq!(runtime.trim_memory(), 64);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(counts.freed.load(Ordering::SeqCst), 2);
}

#[test]
fn unconfirmed_device_release_preserves_installed_charge_after_rejection_and_trim() {
    for mismatched_request in [false, true] {
        let counts = Arc::new(Counts::default());
        let (issuer, captured) = fallible_backend(&counts, mismatched_request, false);
        let (runtime, request) = runtime(&issuer);
        let acquired = DeviceFrame::acquire(runtime.pool(), &issuer, &[request]);

        if mismatched_request {
            assert_eq!(acquired.err().unwrap().kind(), ErrorKind::Device);
            drop(captured.try_recv().unwrap());
        } else {
            let frame = acquired.unwrap();
            let sibling = captured.try_recv().unwrap();
            drop(frame);
            assert_eq!(runtime.trim_memory(), 0);
            assert_eq!(counts.freed.load(Ordering::SeqCst), 0);
            drop(sibling);
        }

        // The fixture really deallocates but withholds confirmation, modelling
        // a native free that succeeded while reporting an earlier async error.
        assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.memory_stats().installed_backing(), 64);
        assert_eq!(runtime.memory_stats().backing_charge(), 64);
        assert_eq!(runtime.memory_stats().cached_charge(), 0);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        assert_eq!(runtime.trim_memory(), 0);
        assert!(DeviceFrame::acquire(runtime.pool(), &issuer, &[request]).is_err());
        assert_eq!(counts.allocated.load(Ordering::SeqCst), 1);

        drop((runtime, issuer));
        assert_eq!(counts.freed.load(Ordering::SeqCst), 1);
    }
}
