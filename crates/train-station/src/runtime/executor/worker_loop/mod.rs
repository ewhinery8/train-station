//! Parked worker loop, startup pin, and rank trampoline.

#[cfg(feature = "parallel")]
use std::mem;
#[cfg(feature = "parallel")]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(feature = "parallel")]
use std::ptr;
#[cfg(all(test, feature = "parallel"))]
use std::sync::atomic::AtomicU8;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "parallel")]
use std::thread;

#[cfg(feature = "parallel")]
use crate::runtime::admission::{mark_cpu_worker, mark_cpu_worker_slot};
#[cfg(feature = "parallel")]
use crate::runtime::executor::state::ExecutorState;
#[cfg(feature = "parallel")]
use crate::runtime::executor::worker::Worker;
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::{
    RankFn, RankJob, SLOT_BUSY, SLOT_EMPTY, SLOT_READY, StatePtr,
};
#[cfg(feature = "parallel")]
use crate::runtime::hardware::{AffinityPolicy, HardwareProfile, PlacementClass};

/// Test hold after the waiter has decided to park and before `thread::park`.
/// `1` arms it, the waiter stores `2`, the publisher runs, then stores `0`.
#[cfg(all(test, feature = "parallel"))]
pub(super) static PARK_GATE: AtomicU8 = AtomicU8::new(0);

#[cfg(all(test, feature = "parallel"))]
static SPIN_HINTS: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "parallel")]
pub(super) fn stopping(state: &ExecutorState, worker: &Worker) -> bool {
    state.shutdown.load(Ordering::Acquire) || worker.retire.load(Ordering::Acquire)
}

#[cfg(feature = "parallel")]
pub(super) fn worker_main(state: StatePtr, index: usize) {
    // SAFETY: CpuExecutor joins before exclusive state destruction; direct test
    // publishers keep state shared-borrowed until their explicit helper join.
    let state = unsafe { &*state.0 };
    mark_cpu_worker_slot(ptr::from_ref(state).cast(), index, 0);
    let worker = &state.workers[index];
    worker
        .pthread
        .store(HardwareProfile::current_pthread(), Ordering::Release);
    pin_worker(state, index);

    // SAFETY: STARTING owner waits for ready before LIVE; this worker owns the id cell.
    unsafe { *worker.thread_id.get() = Some(thread::current().id()) };
    worker.ready.store(true, Ordering::Release);

    loop {
        if stopping(state, worker) {
            mark_cpu_worker(false, 0);
            return;
        }

        if take_job(worker) {
            continue;
        }

        if spin_before_park(state, worker) {
            continue;
        }

        // A job publisher stores the slot, fences once and unparks a helper whose
        // `parked` it then reads set. This SeqCst store precedes the slot recheck, so
        // in the total order either the recheck sees the job or the publisher sees the
        // flag. Stop and retire paths bump `wake` and unpark unconditionally: the load
        // below is their generation, and `park` keeps an unpark that arrived first.
        worker.parked.store(true, Ordering::SeqCst);
        let wake_generation = worker.wake.load(Ordering::Acquire);
        if take_job(worker)
            || stopping(state, worker)
            || worker.wake.load(Ordering::Acquire) != wake_generation
        {
            worker.parked.store(false, Ordering::Release);
            continue;
        }

        #[cfg(test)]
        hold_park_gate();
        thread::park();
        worker.parked.store(false, Ordering::Release);
    }
}

/// Polls for the next job for the options' bounded budget. A helper that has just run a
/// job usually gets its next one within microseconds, far sooner than a parked thread
/// wakes.
#[cfg(feature = "parallel")]
fn spin_before_park(state: &ExecutorState, worker: &Worker) -> bool {
    for _ in 0..state.options.spin_iterations() {
        if worker.slot_state.load(Ordering::Acquire) == SLOT_READY || stopping(state, worker) {
            return true;
        }
        std::hint::spin_loop();
        #[cfg(test)]
        SPIN_HINTS.fetch_add(1, Ordering::Relaxed);
    }
    false
}

#[cfg(feature = "parallel")]
fn pin_worker(state: &ExecutorState, index: usize) {
    let worker = &state.workers[index];
    let cpu = worker.pin_cpu.load(Ordering::Acquire);

    #[cfg(test)]
    if state.pin_fail.load(Ordering::Acquire) {
        worker.pin_ok.store(false, Ordering::Release);
        worker
            .placement
            .store(PlacementClass::Unpinned as u8, Ordering::Release);

        if state.options.affinity() == AffinityPolicy::Required {
            worker.retire.store(true, Ordering::Release);
        }

        return;
    }

    if state.options.affinity() == AffinityPolicy::Unpinned || cpu == u32::MAX {
        worker.pin_ok.store(false, Ordering::Release);
        worker
            .placement
            .store(PlacementClass::Unpinned as u8, Ordering::Release);
        return;
    }

    match HardwareProfile::pin_current_thread(cpu) {
        Ok(true) => worker.pin_ok.store(true, Ordering::Release),
        Ok(false) | Err(()) if state.options.affinity() == AffinityPolicy::Automatic => {
            worker.pin_ok.store(false, Ordering::Release);
            worker
                .placement
                .store(PlacementClass::Unpinned as u8, Ordering::Release);
        }
        Ok(false) | Err(()) => {
            worker.pin_ok.store(false, Ordering::Release);
            worker.retire.store(true, Ordering::Release);
        }
    }
}

#[cfg(feature = "parallel")]
fn take_job(worker: &Worker) -> bool {
    if worker
        .slot_state
        .compare_exchange(SLOT_READY, SLOT_BUSY, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return false;
    }

    // Single writer: this helper.
    worker.taken.store(
        worker.taken.load(Ordering::Relaxed).wrapping_add(1),
        Ordering::Relaxed,
    );

    let rank = worker.slot_rank.load(Ordering::Acquire);
    mark_cpu_worker(true, rank);
    let job = worker.slot_job.load(Ordering::Acquire);
    let run = worker.slot_run.load(Ordering::Acquire);

    if !job.is_null() && !run.is_null() {
        // SAFETY: publisher preserved this RankFn's provenance through a raw pointer.
        let run = unsafe { mem::transmute::<*mut (), RankFn>(run) };
        // SAFETY: publisher paired the trampoline with its live job; grant waits for EMPTY.
        unsafe { run(job, rank) };
    }

    worker.slot_job.store(ptr::null_mut(), Ordering::Release);
    worker.slot_state.store(SLOT_EMPTY, Ordering::Release);
    true
}

#[cfg(feature = "parallel")]
/// # Safety
/// `job` points at a live `RankJob<F>` on the owner's stack, and the grant keeps it alive until
/// the worker slot is observed empty.
pub(super) unsafe fn rank_trampoline<F: Fn(usize)>(job: *const (), rank: usize) {
    // SAFETY: job points at RankJob<F> live on the owner's stack for this wait.
    let job = unsafe { &*job.cast::<RankJob<F>>() };

    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| (job.body)(rank)))
        && !job.panicked.swap(true, Ordering::AcqRel)
    {
        // SAFETY: remaining is not yet zero; this thread exclusively stores the first panic.
        unsafe { *job.panic_slot.get() = Some(payload) };
    }

    if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        job.owner.unpark();
    }
}

/// Waits until every rank of a job has finished: `spins` polls, then the park protocol.
///
/// Ranks of one launch finish close together, so the caller polls before it parks; a
/// parked caller costs the last helper a wake call and itself a wake-up.
#[cfg(feature = "parallel")]
pub(super) fn wait_remaining(remaining: &AtomicUsize, spins: u16) {
    for _ in 0..spins {
        if remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }

    loop {
        let seen = remaining.load(Ordering::Acquire);
        if seen == 0 {
            return;
        }

        // The last rank's AcqRel `fetch_sub` happens-before its `unpark`.
        // A zero stored after this recheck still unparks. `park` keeps a token
        // that arrived between the recheck and the park.
        if remaining.load(Ordering::Acquire) != seen {
            continue;
        }

        #[cfg(test)]
        hold_park_gate();
        thread::park();
    }
}

#[cfg(all(test, feature = "parallel"))]
fn hold_park_gate() {
    if PARK_GATE
        .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        while PARK_GATE.load(Ordering::Acquire) == 2 {
            std::hint::spin_loop();
        }
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
