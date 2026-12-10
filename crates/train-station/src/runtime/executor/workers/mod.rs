//! Persistent worker slots, pinning, and scoped job publication.

#[cfg(feature = "parallel")]
use std::any::Any;
#[cfg(feature = "parallel")]
use std::cell::UnsafeCell;
#[cfg(feature = "parallel")]
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(feature = "parallel")]
use std::ptr;
#[cfg(all(test, feature = "parallel"))]
use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
#[cfg(feature = "parallel")]
use std::sync::atomic::Ordering;
#[cfg(feature = "parallel")]
use std::thread::{self, Thread};

#[cfg(feature = "parallel")]
use crate::error::ErrorKind;
#[cfg(feature = "parallel")]
use crate::error::TensorError;
use crate::runtime::executor::state::ExecutorState;
use crate::runtime::executor::worker::Worker;
#[cfg(feature = "parallel")]
use crate::runtime::executor::worker_loop::wait_remaining;
use crate::runtime::hardware::{CpuExecutionOptions, HardwareProfile, PlacementClass};

/// Helpers need room for the same debug kernel frames as the usual main thread.
#[cfg(feature = "parallel")]
pub(super) const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

pub(in crate::runtime) const LIFE_EMPTY: u8 = 0;
pub(in crate::runtime) const LIFE_STARTING: u8 = 1;
pub(in crate::runtime) const LIFE_LIVE: u8 = 2;
pub(in crate::runtime) const LIFE_RETIRING: u8 = 3;
pub(in crate::runtime) const SLOT_EMPTY: u8 = 0;
#[cfg(feature = "parallel")]
pub(in crate::runtime) const SLOT_READY: u8 = 1;
#[cfg(feature = "parallel")]
pub(in crate::runtime) const SLOT_BUSY: u8 = 2;
pub(in crate::runtime) struct DormantSpec {
    pub options: CpuExecutionOptions,
    pub profile: HardwareProfile,
    pub slots: usize,
    pub cap: usize,
    pub persistent: usize,
}

pub(in crate::runtime) use crate::runtime::admission::worker_set::WorkerSet;
/// Snapshot reader count on its own line: `load_profile` RMWs it while `epoch`,
/// `local_cap` and admission fields beside it are read per op.
#[repr(align(64))]
pub(in crate::runtime) struct ReaderCount(pub(in crate::runtime) AtomicUsize);
#[cfg(feature = "parallel")]
pub(in crate::runtime) struct StatePtr(pub(in crate::runtime) *const ExecutorState);
// SAFETY: CpuExecutor joins under a shared state borrow before its Arc drops;
// direct test publishers join their helpers before releasing the state.
#[cfg(feature = "parallel")]
unsafe impl Send for StatePtr {}
#[cfg(feature = "parallel")]
pub(in crate::runtime) type RankFn = unsafe fn(*const (), usize);
#[cfg(feature = "parallel")]
pub(in crate::runtime) struct RankJob<F> {
    pub(in crate::runtime) body: F,
    pub(in crate::runtime) remaining: AtomicUsize,
    pub(in crate::runtime) panicked: AtomicBool,
    pub(in crate::runtime) panic_slot: UnsafeCell<Option<Box<dyn Any + Send>>>,
    pub(in crate::runtime) owner: Thread,
}
// SAFETY: remaining/panic cells are joined before RankJob drops.
#[cfg(feature = "parallel")]
unsafe impl<F: Sync> Sync for RankJob<F> {}

#[cfg(feature = "parallel")]
pub(in crate::runtime) struct RankPublish<F> {
    pub workers: WorkerSet,
    pub rank_base: usize,
    pub caller_rank0: bool,
    pub body: F,
}

#[cfg(feature = "parallel")]
pub(super) struct RankWait<'a> {
    pub(super) remaining: &'a AtomicUsize,
    pub(super) state: &'a ExecutorState,
    pub(super) workers: WorkerSet,
}

#[cfg(feature = "parallel")]
impl Drop for RankWait<'_> {
    fn drop(&mut self) {
        wait_remaining(self.remaining, self.state.options.spin_iterations());
        // The last trampoline still reads its job's owner after decrementing
        // remaining. Retire every slot before RankJob can drop, including unwind.
        self.state.drain(self.workers);
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
// SAFETY: profile Arcs retire after snapshot_readers drain; worker cells use life/readers.
unsafe impl Send for ExecutorState {}
// SAFETY: same publication protocol as Send; readers use atomic acquire.
unsafe impl Sync for ExecutorState {}
// SAFETY: join/thread cells are written under STARTING and read under LIVE+readers.
unsafe impl Send for Worker {}
// SAFETY: slot atomics publish jobs; join cell is exclusive to spawn/drop.
unsafe impl Sync for Worker {}

#[cfg(feature = "parallel")]
struct OnceJob<F, R> {
    body: UnsafeCell<Option<F>>,
    result: UnsafeCell<Option<R>>,
    remaining: AtomicUsize,
    panicked: AtomicBool,
    panic_slot: UnsafeCell<Option<Box<dyn Any + Send>>>,
    owner: Thread,
}

#[cfg(feature = "parallel")]
pub(super) fn place_typed<F: FnOnce() -> R + Send, R: Send>(
    state: &ExecutorState,
    index: usize,
    body: F,
) -> Result<R, TensorError> {
    let job = OnceJob {
        body: UnsafeCell::new(Some(body)),
        result: UnsafeCell::new(None),
        remaining: AtomicUsize::new(1),
        panicked: AtomicBool::new(false),
        panic_slot: UnsafeCell::new(None),
        owner: thread::current(),
    };

    let run: RankFn = once_trampoline::<F, R>;
    let job_ptr = ptr::from_ref(&job).cast::<()>().cast_mut();

    let worker = &state.workers[index];
    worker.slot_rank.store(0, Ordering::Relaxed);
    worker.slot_job.store(job_ptr, Ordering::Relaxed);
    worker.slot_run.store(run as *mut (), Ordering::Relaxed);
    worker.slot_state.store(SLOT_READY, Ordering::Release);
    worker.wake.fetch_add(1, Ordering::Release);
    state.unpark(index);

    wait_remaining(&job.remaining, state.options.spin_iterations());
    let mut done = WorkerSet::empty();
    done.insert(index);
    state.drain(done);

    if job.panicked.load(Ordering::Acquire) {
        // SAFETY: the worker stored the payload before remaining hit zero, and this thread waited.
        if let Some(payload) = unsafe { (*job.panic_slot.get()).take() } {
            resume_unwind(payload);
        }
    }

    // SAFETY: the worker finished before this read; it is the only writer of `result`.
    unsafe { (*job.result.get()).take() }.ok_or_else(|| {
        TensorError::new(
            ErrorKind::Execution,
            "serial CPU placement produced no result",
        )
    })
}

/// # Safety
/// `job` points at a live `OnceJob<F, R>`. Exactly one worker calls this, and the
/// owner does not touch the job until `remaining` is zero. `F` and `R` are `Send`.
#[cfg(feature = "parallel")]
unsafe fn once_trampoline<F: FnOnce() -> R + Send, R: Send>(job: *const (), _rank: usize) {
    // SAFETY: caller published this job and waits for remaining == 0.
    let job = unsafe { &*job.cast::<OnceJob<F, R>>() };
    // SAFETY: this worker is the only taker of `body`.
    let body = unsafe { (*job.body.get()).take() };

    if let Some(body) = body {
        match catch_unwind(AssertUnwindSafe(body)) {
            Ok(value) => {
                // SAFETY: the owner waits for remaining == 0 before reading `result`.
                unsafe { *job.result.get() = Some(value) };
            }
            Err(payload) => {
                if !job.panicked.swap(true, Ordering::AcqRel) {
                    // SAFETY: first panic exclusively stores the payload.
                    unsafe { *job.panic_slot.get() = Some(payload) };
                }
            }
        }
    }

    if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        job.owner.unpark();
    }
}

pub(super) fn pack_account(reserved: u32, held: u32) -> u64 {
    (u64::from(held) << 32) | u64::from(reserved)
}

pub(super) fn unpack_account(word: u64) -> (u32, u32) {
    (word as u32, (word >> 32) as u32)
}

pub(super) fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

pub(super) fn units(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

pub(super) fn placement_class(profile: &HardwareProfile, smt: bool) -> PlacementClass {
    if profile.heterogeneous() {
        PlacementClass::Heterogeneous
    } else if smt {
        PlacementClass::Smt
    } else {
        PlacementClass::PhysicalCore
    }
}
