//! Last-access retirement and exclusive ready-slot ownership.

#[cfg(feature = "validation")]
pub(super) mod lookup_validation;

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

use crate::memory::{
    headers::Block,
    pool::siding::{READY_SLOTS, ReadySlot, SLOTS_PER_OPPORTUNITY},
    pool::tests::support::{policy_pool, request},
};
use crate::runtime::{
    Completion, DeviceInstance, EventId, StreamId, Submission, SubmissionResources,
};
use crate::{ErrorKind, TensorError};

#[test]
fn detailed_backing_refusals_preserve_pressure_retry_classification() {
    let pool = policy_pool(128, 0);
    let allocation = pool.checkout(&request(128, 64)).unwrap();

    let pressure = pool.probe_reservation(64).unwrap_err();
    assert!(crate::memory::Pool::can_retry_allocation(&pressure));
    let impossible = pool.probe_reservation(192).unwrap_err();
    assert!(!crate::memory::Pool::can_retry_allocation(&impossible));
    assert!(!crate::memory::Pool::can_retry_allocation(
        &TensorError::new(ErrorKind::Device, "unrelated failure")
    ));
    assert_eq!(pool.memory_stats().backing_charge(), 128);

    drop(allocation);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
}

#[test]
fn effective_policy_tracks_shared_live_replacements() {
    let pool = crate::memory::Pool::new();
    let shared = Arc::clone(&pool);
    assert_eq!(
        pool.memory_policy(),
        crate::memory::MemoryPolicy::unbounded()
    );

    let fixed = crate::memory::MemoryPolicy::bounded(1024, 512)
        .unwrap()
        .with_retention(crate::memory::RetentionMode::Fixed);

    shared.set_policy(fixed);
    assert_eq!(pool.memory_policy(), fixed);
    pool.set_policy(crate::memory::MemoryPolicy::unbounded());
    assert_eq!(shared.memory_policy(), crate::memory::MemoryPolicy::DEFAULT);
}

#[derive(Default)]
struct Pending {
    complete: AtomicBool,
    waits: AtomicUsize,
}

// SAFETY: no accesses are submitted; false completion conservatively models pending work.
unsafe impl Completion for Arc<Pending> {
    fn wait(&self) -> Result<(), TensorError> {
        self.waits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }
}

#[test]
fn pending_backing_survives_maintenance_class_trim_and_pressure() {
    let pool = policy_pool(256, 256);
    let request = request(64, 64);
    let pending = Arc::new(Pending::default());
    let mut allocations: Vec<_> = (0..4).map(|_| pool.checkout(&request).unwrap()).collect();

    // SAFETY: synthetic event with no accesses or retained allocation owners.
    let submission = unsafe {
        Submission::new(
            EventId::new(StreamId::new(DeviceInstance::HOST_CPU, 0), 0),
            Arc::clone(&pending),
            SubmissionResources::new(),
        )
    };

    for allocation in &mut allocations {
        allocation.retire_after(submission.clone());
    }
    drop(allocations);
    let before = pool.memory_stats();

    for _ in 0..READY_SLOTS / SLOTS_PER_OPPORTUNITY {
        pool.offer_maintenance(0, 64);
    }
    assert_eq!(pool.diagnostics().slots_inspected, READY_SLOTS as u64);
    assert_eq!(pool.retention_cursor(), READY_SLOTS);
    pool.trim_class(64, 64);
    assert_eq!(pool.trim_ready(), 0);
    assert_eq!(
        pool.probe_reservation(64).unwrap_err().kind(),
        ErrorKind::Allocation
    );
    assert_eq!(pool.memory_stats(), before);
    assert_eq!(pending.waits.load(Ordering::Relaxed), 0);
    assert_eq!(pool.diagnostics().header_destroys, 0);

    pending.complete.store(true, Ordering::Release);
    pool.probe_reservation(64).unwrap();
    assert_eq!(pool.memory_stats().backing_charge(), 192);
    assert_eq!(pool.trim_ready(), 192);
    assert_eq!(pool.trim_ready(), 0);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert_eq!(pool.memory_stats().cached_charge(), 0);
    assert_eq!(pool.diagnostics().header_destroys, 4);
}

#[test]
fn reserved_slot_excludes_concurrent_take_and_return_and_restores_on_unwind() {
    let block = Block::allocate_host(64, 64, DeviceInstance::HOST_CPU).unwrap();
    let raw = Box::into_raw(block);
    let slot = AtomicPtr::new(raw);

    let result = std::panic::catch_unwind(|| {
        let entry = ReadySlot::acquire(&slot).unwrap();

        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    assert!(ReadySlot::acquire(&slot).is_none());
                    assert!(
                        slot.compare_exchange(
                            ptr::null_mut(),
                            ptr::null_mut(),
                            Ordering::Release,
                            Ordering::Relaxed
                        )
                        .is_err()
                    );
                })
                .join()
                .unwrap();
        });

        assert_eq!(entry.block().capacity(), 64);
        panic!("restore the inspected slot");
    });

    assert!(result.is_err());
    assert_eq!(slot.load(Ordering::Relaxed), raw);
    drop(ReadySlot::acquire(&slot).unwrap().take());
    assert!(slot.load(Ordering::Relaxed).is_null());
}
