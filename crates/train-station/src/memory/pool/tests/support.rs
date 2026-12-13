use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use super::super::{AllocationRequest, Pool};
use crate::error::TensorError;
use crate::memory::{Allocation, MemoryPolicy, MemoryStats};
use crate::runtime::DeviceInstance;

/// Pauses one return after cache admission and before slot publication.
#[derive(Debug)]
pub(in super::super) struct CacheReturnGate {
    pub(in super::super) reserved: Barrier,
    pub(in super::super) resume: Barrier,
    armed: AtomicBool,
}

impl CacheReturnGate {
    pub(in super::super) fn new() -> Self {
        Self {
            reserved: Barrier::new(2),
            resume: Barrier::new(2),
            armed: AtomicBool::new(true),
        }
    }
}

impl Pool {
    pub(in super::super) fn pause_cached_return(&self) {
        if let Some(gate) = self.cache_return_gate.get()
            && gate.armed.swap(false, Ordering::Relaxed)
        {
            gate.reserved.wait();
            gate.resume.wait();
        }
    }
}

pub(in super::super) fn request(bytes: usize, alignment: usize) -> AllocationRequest {
    AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes,
        alignment,
        device: DeviceInstance::HOST_CPU,
    }
}

pub(in super::super) fn policy_pool(backing: usize, cache: usize) -> Arc<Pool> {
    Pool::from_policy(MemoryPolicy::bounded(backing, cache).expect("policy"))
}

pub(in super::super) fn layout_size(bytes: usize, alignment: usize) -> usize {
    std::alloc::Layout::from_size_align(bytes, alignment)
        .expect("layout")
        .pad_to_align()
        .size()
}

pub(in super::super) fn allocation_error(result: Result<Allocation, TensorError>) -> TensorError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("expected allocation error"),
    }
}

pub(in super::super) fn assert_stats(pool: &Pool, expected: MemoryStats) {
    assert_eq!(pool.memory_stats(), expected);
}

pub(in super::super) fn marked_blocks(pool: &Arc<Pool>, charge: usize) -> Vec<Allocation> {
    (1u8..=6)
        .map(|value| {
            let mut allocation = pool.checkout(&request(charge, 64)).expect("live");
            assert_eq!(allocation.charge(), charge);
            // SAFETY: exclusive nonempty host checkout; both offsets are in bounds.
            unsafe {
                allocation.as_mut_ptr().write(value);
                allocation.as_mut_ptr().add(charge - 1).write(value + 10);
            }
            allocation
        })
        .collect()
}

pub(in super::super) fn assert_live_markers(live: &[Allocation]) {
    for (allocation, value) in live.iter().zip(1u8..=6) {
        // SAFETY: these exclusive checkouts still own the two initialized bytes.
        unsafe {
            assert_eq!(allocation.as_ptr().read(), value);
            assert_eq!(
                allocation.as_ptr().add(allocation.charge() - 1).read(),
                value + 10
            );
        }
    }
}
