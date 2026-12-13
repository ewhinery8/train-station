//! The incumbent readback cost census. The bounded-offset candidate is unselected until
//! completed readbacks are measured; these assertions deliberately record the
//! current layout-preserving prefix, including bytes outside logical demand.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::kernel::KernelOutcome;
use train_station::memory::{AllocationRequest, MemoryPolicy};
use train_station::runtime::{
    AllocationHandle, CpuExecutionOptions, CpuThreading, Device, DeviceMemory, MemoryKind,
};
use train_station::{BuiltinCpuProvider, Runtime, SliceRange, Tensor, TensorError};

use super::support::{FOREIGN, Fake, State};

#[derive(Debug, Default)]
struct Counts {
    bytes: AtomicUsize,
    transfers: AtomicUsize,
    staging_live: AtomicUsize,
    staging_peak: AtomicUsize,
    staging_allocations: AtomicUsize,
}

impl Counts {
    fn reset(&self) {
        assert_eq!(self.staging_live.load(Ordering::SeqCst), 0);
        self.bytes.store(0, Ordering::SeqCst);
        self.transfers.store(0, Ordering::SeqCst);
        self.staging_peak.store(0, Ordering::SeqCst);
        self.staging_allocations.store(0, Ordering::SeqCst);
    }

    fn assert_readback(&self, prefix_bytes: usize) {
        let transfers = usize::from(prefix_bytes != 0);
        assert_eq!(self.bytes.load(Ordering::SeqCst), prefix_bytes);
        assert_eq!(self.transfers.load(Ordering::SeqCst), transfers);
        assert_eq!(self.staging_allocations.load(Ordering::SeqCst), transfers);
        assert_eq!(self.staging_live.load(Ordering::SeqCst), 0);

        // These fixtures use the existing power-of-two bins below 4 KiB and
        // the exact 64 MiB class. Count backing capacity, not logical demand.
        let capacity = if prefix_bytes == 0 {
            0
        } else {
            prefix_bytes.next_power_of_two().max(8)
        };
        assert_eq!(self.staging_peak.load(Ordering::SeqCst), capacity);
    }
}

#[derive(Debug)]
struct Staging {
    backing: AllocationHandle,
    counts: Arc<Counts>,
}

// SAFETY: this adapter retains Fake's original allocation and address unchanged.
// It acquires no second physical backing; dropping it releases that owner once.
unsafe impl DeviceMemory for Staging {
    fn address(&self) -> *mut u8 {
        self.backing.address()
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        self.counts
            .staging_live
            .fetch_sub(self.backing.capacity(), Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct Counting {
    backing: Fake,
    counts: Arc<Counts>,
}

// SAFETY: allocation and copies preserve Fake's ownership, bounds and completion
// contracts. Accounting never dereferences device addresses or retains a handle.
unsafe impl Device for Counting {
    fn allocate(&self, request: &AllocationRequest) -> Result<AllocationHandle, TensorError> {
        let backing = self.backing.allocate(request)?;

        if request.kind() != MemoryKind::PinnedHost {
            return Ok(backing);
        }

        self.counts
            .staging_allocations
            .fetch_add(1, Ordering::SeqCst);
        let live = self
            .counts
            .staging_live
            .fetch_add(request.bytes(), Ordering::SeqCst)
            + request.bytes();
        self.counts.staging_peak.fetch_max(live, Ordering::SeqCst);

        // SAFETY: the retained uncharged handle satisfies the unchanged request;
        // core charges only this returned owner, which releases the original.
        Ok(unsafe {
            AllocationHandle::new(
                *request,
                Staging {
                    backing,
                    counts: Arc::clone(&self.counts),
                },
            )
        })
    }

    /// # Safety
    /// The caller supplies exclusive destination access and initialized source
    /// bytes, retaining both allocations through completion as `Device::copy` requires.
    unsafe fn copy(
        &self,
        destination: &mut AllocationHandle,
        source: &AllocationHandle,
        bytes: usize,
    ) -> Result<KernelOutcome, TensorError> {
        if source.kind() == MemoryKind::Device && destination.kind() == MemoryKind::PinnedHost {
            self.counts.bytes.fetch_add(bytes, Ordering::SeqCst);
            self.counts.transfers.fetch_add(1, Ordering::SeqCst);
        }

        // SAFETY: forwards the caller's exclusive destination, initialized source
        // and retained allocation lifetimes without changing either binding.
        unsafe { self.backing.copy(destination, source, bytes) }
    }

    fn synchronize(&self) -> Result<(), TensorError> {
        self.backing.synchronize()
    }
}

#[test]
fn logical_window_readback_counts_only_demanded_bytes() {
    const BACKING_BYTES: usize = 64 * 1024 * 1024;

    let counts = Arc::new(Counts::default());

    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(MemoryPolicy::bounded(4 * BACKING_BYTES, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(
            FOREIGN,
            Counting {
                backing: Fake(Arc::new(State::default())),
                counts: Arc::clone(&counts),
            },
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let check_observation = |value: &Tensor, (expected, prefix_bytes): (&[f32], usize)| {
            counts.reset();
            assert_eq!(value.to_vec::<f32>().unwrap(), expected);
            counts.assert_readback(prefix_bytes);

            counts.reset();
            let explicit = value.to_device(runtime.cpu_device().unwrap()).unwrap();
            assert_eq!(explicit.layout(), value.layout());
            assert_eq!(explicit.to_vec::<f32>().unwrap(), expected);
            counts.assert_readback(prefix_bytes);
        };

        let length = BACKING_BYTES / size_of::<f32>();
        let backing = Tensor::from_iter((0..length).map(|index| index as f32), &[length])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let tail = backing
            .slice(0, SliceRange::new(length - 1, length))
            .unwrap();

        assert_eq!(tail.layout().byte_offset(), BACKING_BYTES - 4);
        assert_eq!(tail.numel() * size_of::<f32>(), 4);
        check_observation(&tail, (&[(length - 1) as f32], BACKING_BYTES));

        counts.reset();
        assert_eq!(tail.item::<f32>().unwrap(), (length - 1) as f32);
        counts.assert_readback(BACKING_BYTES);

        let dense = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let transposed = dense.transpose(0, 1).unwrap();
        let singleton = dense
            .reshape(&[6])
            .unwrap()
            .slice(0, SliceRange::new(1, 2))
            .unwrap();
        let expanded = singleton.expand(&[5]).unwrap();
        let empty = tail.slice(0, SliceRange::new(0, 0)).unwrap();

        for (value, expected, prefix) in [
            (&dense, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..], 24),
            (&transposed, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..], 24),
            (&expanded, &[2.0; 5][..], 8),
            (&empty, &[][..], 0),
        ] {
            check_observation(value, (expected, prefix));
        }
    });

    assert_eq!(runtime.memory_stats().backing_charge(), 0);
}
