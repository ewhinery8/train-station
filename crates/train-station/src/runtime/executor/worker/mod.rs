//! One persistent CPU worker slot: its thread, placement, and lifecycle flags.

use std::cell::UnsafeCell;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::thread::{self, Thread, ThreadId};

use crate::runtime::admission::{release_persistent, unregister_admission};
use crate::runtime::executor::state::ExecutorState;
use crate::runtime::executor::workers::{LIFE_EMPTY, LIFE_LIVE, SLOT_EMPTY, units, unpack_account};
use crate::runtime::hardware::PlacementClass;

/// Starts cache lines of their own for the fields declared after it.
///
/// Adjacent-line prefetchers pair lines, so the unit is two lines.
#[repr(align(128))]
pub(in crate::runtime) struct OwnLines;

/// One helper slot of an executor.
///
/// The fields come in two groups on separate cache lines. Callers read and write the first
/// group for every launch (occupancy, liveness, readers, placement). An idle helper polls
/// the second: its job slot and its retire flag, which change once per launch and once per
/// lifetime. Sharing a line would make every caller write evict the line the helper polls.
#[repr(C)]
pub(in crate::runtime) struct Worker {
    pub(in crate::runtime) join: UnsafeCell<Option<thread::JoinHandle<()>>>,
    pub(in crate::runtime) thread: UnsafeCell<Option<Thread>>,
    pub(in crate::runtime) thread_id: UnsafeCell<Option<ThreadId>>,
    pub(in crate::runtime) pin_cpu: AtomicU32,
    pub(in crate::runtime) placement: AtomicU8,
    pub(in crate::runtime) ready: AtomicBool,
    pub(in crate::runtime) pin_ok: AtomicBool,
    pub(in crate::runtime) life: AtomicU8,
    pub(in crate::runtime) readers: AtomicUsize,
    pub(in crate::runtime) pthread: AtomicUsize,
    pub(in crate::runtime) occupied: AtomicBool,
    pub(in crate::runtime) admit: AtomicBool,
    pub(in crate::runtime) requested_cpu: AtomicU32,
    pub(in crate::runtime) rebinders: AtomicUsize,
    pub(in crate::runtime) held: AtomicBool,
    /// The helper's own lines start here.
    polled: OwnLines,
    pub(in crate::runtime) slot_state: AtomicU8,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(in crate::runtime) slot_rank: AtomicUsize,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(in crate::runtime) slot_job: AtomicPtr<()>,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(in crate::runtime) slot_run: AtomicPtr<()>,
    pub(in crate::runtime) wake: AtomicU64,
    pub(in crate::runtime) retire: AtomicBool,
    /// Set by the helper before it parks and cleared when it runs again. A publisher
    /// that posted a job reads it after one fence and unparks only a helper that set it.
    pub(in crate::runtime) parked: AtomicBool,
    /// Jobs this helper has taken. Only the helper writes it.
    pub(in crate::runtime) taken: AtomicU64,
}

impl Worker {
    pub(in crate::runtime) fn new() -> Self {
        Self {
            join: UnsafeCell::new(None),
            thread: UnsafeCell::new(None),
            thread_id: UnsafeCell::new(None),
            pin_cpu: AtomicU32::new(u32::MAX),
            placement: AtomicU8::new(PlacementClass::Unpinned as u8),
            ready: AtomicBool::new(false),
            pin_ok: AtomicBool::new(false),
            life: AtomicU8::new(LIFE_EMPTY),
            readers: AtomicUsize::new(0),
            pthread: AtomicUsize::new(0),
            occupied: AtomicBool::new(false),
            admit: AtomicBool::new(true),
            requested_cpu: AtomicU32::new(u32::MAX),
            rebinders: AtomicUsize::new(0),
            held: AtomicBool::new(false),
            polled: OwnLines,
            slot_state: AtomicU8::new(SLOT_EMPTY),
            slot_rank: AtomicUsize::new(0),
            slot_job: AtomicPtr::new(ptr::null_mut()),
            slot_run: AtomicPtr::new(ptr::null_mut()),
            wake: AtomicU64::new(0),
            retire: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            taken: AtomicU64::new(0),
        }
    }

    pub(in crate::runtime) fn placement_class(&self) -> PlacementClass {
        match self.placement.load(Ordering::Acquire) {
            0 => PlacementClass::PhysicalCore,
            1 => PlacementClass::Smt,
            2 => PlacementClass::Heterogeneous,
            _ => PlacementClass::Unpinned,
        }
    }
}

impl Drop for ExecutorState {
    fn drop(&mut self) {
        // Dormant construction can fail before a CpuExecutor owns the state.
        // Published executors already unregistered and joined in their Drop.
        unregister_admission(ptr::from_ref(&self.admission));
        let (reserved, _) = unpack_account(self.account.load(Ordering::SeqCst));
        release_persistent(units(reserved));

        while self.snapshot_readers.0.load(Ordering::Acquire) != 0 {
            thread::yield_now();
        }

        let ptr = self.profile.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: workers joined and snapshot readers drained; unique Arc owner.
            unsafe {
                drop(Arc::from_raw(ptr));
            }
        }
    }
}

impl ExecutorState {
    /// Called by the enclosing owner while state and admission borrows are shared.
    pub(super) fn stop_workers(&self) {
        self.shutdown.store(true, Ordering::Release);

        for index in 0..self.workers.len() {
            self.workers[index].retire.store(true, Ordering::Release);
            self.workers[index].wake.fetch_add(1, Ordering::Release);
            self.unpark_owned(index);
        }

        for index in 0..self.workers.len() {
            self.join_index(index);
        }
    }

    pub(in crate::runtime) fn live_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|worker| worker.life.load(Ordering::Acquire) == LIFE_LIVE)
            .count()
    }

    pub(in crate::runtime) fn join_index(&self, index: usize) {
        let worker = &self.workers[index];

        // Pairs with reader entry/state checks and LIVE -> RETIRING in one order.
        while worker.readers.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }

        // SAFETY: exclusive STARTING/RETIRING owner after readers drained.
        let handle = unsafe { (*worker.join.get()).take() };
        if let Some(handle) = handle {
            let _ = handle.join();
        }

        // SAFETY: exclusive STARTING/RETIRING owner after readers drained.
        unsafe {
            *worker.thread.get() = None;
            *worker.thread_id.get() = None;
        }

        worker.pthread.store(0, Ordering::Release);
        worker.ready.store(false, Ordering::Release);
        worker.pin_ok.store(false, Ordering::Release);
        worker.retire.store(false, Ordering::Release);
        worker.life.store(LIFE_EMPTY, Ordering::Release);
        self.unhold_worker(index);
    }
}

#[cfg(test)]
mod tests;
