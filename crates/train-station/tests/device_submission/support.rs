use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use train_station::kernel::KernelOutcome;
use train_station::memory::AllocationRequest;
use train_station::runtime::{
    AllocationHandle, Completion, Device, DeviceIdentity, DeviceMemory, EventId, MemoryDomain,
    MemoryKind, StreamId, Submission, SubmissionResources,
};
use train_station::{ErrorKind, TensorError};

pub const FOREIGN: DeviceIdentity = DeviceIdentity::new("controlled-device", "1.0.0", "first")
    .with_memory_domain(MemoryDomain::Device);

#[derive(Debug, Default)]
pub struct Gate {
    open: AtomicBool,
    waiter: OnceLock<std::thread::Thread>,
}

impl Gate {
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    pub fn wait(&self) {
        self.waiter.set(std::thread::current()).ok();
        while !self.open.load(Ordering::Acquire) {
            std::thread::park();
        }
    }

    pub fn open(&self) {
        self.open.store(true, Ordering::Release);
        if let Some(waiter) = self.waiter.get() {
            waiter.unpark();
        }
    }
}

#[derive(Debug, Default)]
pub struct State {
    pub output_ready: Gate,
    pub release_reader: Gate,
    pub retired: Gate,
    pub observation: Gate,
    pub allocated: AtomicUsize,
    pub freed: AtomicUsize,
    pub launches: AtomicUsize,
    pub downloads: AtomicUsize,
    pub fail: AtomicBool,
    pub async_first: bool,
}

pub struct Backing {
    pointer: NonNull<u8>,
    layout: Layout,
    state: Arc<State>,
}
// SAFETY: unique raw allocation; publication is immutable or explicitly exclusive.
unsafe impl Send for Backing {}
// SAFETY: shared ownership does not grant writes; only unsafe Device::copy/fill writes.
unsafe impl Sync for Backing {}
// SAFETY: exact original allocation and deallocator survive the device/runtime.
unsafe impl DeviceMemory for Backing {
    fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: original live allocation and exact original layout, released once.
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
        self.state.freed.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone)]
pub struct Fake(pub Arc<State>);

pub struct Finished(pub Arc<State>);
// SAFETY: retired opens after every handle and reader has stopped; error is terminal.
unsafe impl Completion for Finished {
    fn wait(&self) -> Result<(), TensorError> {
        self.0.observation.open();
        self.0.retired.wait();
        if self.0.fail.load(Ordering::Acquire) {
            Err(TensorError::new(
                train_station::ErrorKind::Execution,
                "controlled terminal device loss",
            ))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        self.0.retired.open.load(Ordering::Acquire)
    }
}

// SAFETY: only this fake backend dereferences its host-backed opaque addresses;
// every async access uses pinned staging and returns its controlled last-reader event.
unsafe impl Device for Fake {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        assert_ne!(request.kind(), MemoryKind::Host);
        let layout = Layout::from_size_align(request.bytes().max(1), request.alignment()).unwrap();
        // SAFETY: nonzero valid layout; allocation is owned by Backing immediately.
        let pointer = NonNull::new(unsafe { alloc(layout) }).unwrap();
        self.0.allocated.fetch_add(1, Ordering::SeqCst);

        // SAFETY: exact size/alignment, original ownership and declared fake context.
        Ok(unsafe {
            AllocationHandle::new(
                *request,
                Backing {
                    pointer,
                    layout,
                    state: std::sync::Arc::clone(&self.0),
                },
            )
        })
    }

    /// # Safety
    /// The `Device::copy` contract: the caller has exclusive destination access, initialized source
    /// bytes, and retains both until completion.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        assert!(bytes <= source.capacity() && bytes <= destination.capacity());

        if source.kind() == MemoryKind::Device && destination.kind() == MemoryKind::PinnedHost {
            self.0.downloads.fetch_add(1, Ordering::SeqCst);
        }

        let first = self.0.launches.fetch_add(1, Ordering::SeqCst) == 0;
        if !self.0.async_first || !first {
            // SAFETY: caller supplies exclusive destination/readable source; fake
            // allocations and pinned spans are real host backing with checked extents.
            unsafe {
                std::ptr::copy_nonoverlapping(source.address(), destination.address(), bytes);
            }
            return Ok(KernelOutcome::Ready);
        }

        assert_ne!(source.kind(), MemoryKind::Host);
        assert_ne!(destination.kind(), MemoryKind::Host);
        let input = source.clone();
        let output = destination.clone();
        let state = std::sync::Arc::clone(&self.0);

        std::thread::spawn(move || {
            // SAFETY: cloned handles keep both valid regions alive; exclusive
            // unpublished destination has no host observer before completion.
            unsafe {
                std::ptr::copy_nonoverlapping(input.address(), output.address(), bytes);
            }
            state.output_ready.open();
            state.release_reader.wait();

            // A final read after output-ready makes the last-reader distinction real.
            // SAFETY: nonempty checked copy keeps input alive through this read.
            if bytes != 0 {
                // SAFETY: handle remains owned; opaque padding is read only as MaybeUninit.
                std::hint::black_box(unsafe {
                    input.address().cast::<std::mem::MaybeUninit<u8>>().read()
                });
            }
            drop((input, output));
            state.retired.open();
        });

        let event = EventId::new(StreamId::new(destination.device(), 0), 1);
        // SAFETY: worker keeps handles alive and opens retired only after final use.
        Ok(KernelOutcome::Submitted(unsafe {
            Submission::new(
                event,
                Finished(std::sync::Arc::clone(&self.0)),
                SubmissionResources::new(),
            )
        }))
    }

    fn supports_fill(&self, dtype: &train_station::Dtype) -> bool {
        dtype == &train_station::F32_DTYPE
    }

    /// # Safety
    /// The caller grants exclusive destination access through terminal completion.
    unsafe fn fill(
        &self,
        destination: &mut AllocationHandle,
        encoding: &[u8],
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        if encoding.len() != 4 || !bytes.is_multiple_of(4) || bytes > destination.capacity() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "invalid mock F32 fill span",
            ));
        }

        for offset in (0..bytes).step_by(4) {
            // SAFETY: checked whole-element prefix in exclusive host-backed mock storage.
            unsafe {
                destination
                    .address()
                    .add(offset)
                    .copy_from_nonoverlapping(encoding.as_ptr(), 4);
            }
        }

        Ok(KernelOutcome::Ready)
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        if self.0.async_first && self.0.launches.load(Ordering::Acquire) != 0 {
            Finished(std::sync::Arc::clone(&self.0)).wait()
        } else {
            Ok(())
        }
    }
}
