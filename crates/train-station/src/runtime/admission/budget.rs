//! Admission request types, process admission budget, and CPU-worker thread markers.
use std::cell::Cell;
use std::ptr;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::{
    admission::{
        ADMISSION_ACTIVE, ADMISSION_CALLERS, ADMISSION_CAP, ADMISSION_READERS, ADMISSION_RESERVED,
        ADMISSION_TABLE, Admission, PUBLISHED_WAITERS,
    },
    hardware::{HardwareProfile, PlacementPreference},
};

/// Identifies a client registered on a [`CpuExecutor`](crate::runtime::CpuExecutor), the owner of
/// its outstanding grants.
///
/// An id never identifies a client of a later executor instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ClientId {
    executor: usize,
    slot: u32,
    generation: u64,
}

/// Priority class of an admission request; production work outranks tuning.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AdmissionPriority {
    /// Work that serves the caller's result.
    Production = 0,
    /// Compilation or tuning work that yields to production.
    Tuning = 1,
}

/// A request to admit a team of workers for one client at a given priority.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AdmissionRequest {
    pub(in crate::runtime) client: ClientId,
    pub(in crate::runtime) requested: usize,
    pub(in crate::runtime) priority: AdmissionPriority,
    pub(in crate::runtime) preferred_numa: Option<u32>,
}

impl ClientId {
    /// The home client of whichever executor receives it; it always exists.
    pub const HOME: Self = Self {
        executor: 0,
        slot: 0,
        generation: 0,
    };

    #[inline]
    pub(in crate::runtime) const fn from_parts(
        executor: usize,
        slot: u32,
        generation: u64,
    ) -> Self {
        Self {
            executor,
            slot,
            generation,
        }
    }

    /// Registration slot of the client.
    #[inline]
    pub const fn index(self) -> u32 {
        self.slot
    }

    /// Counter that tells a reused slot from its earlier occupant.
    #[inline]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Non-recycled process-local identity of the issuing executor; zero for [`Self::HOME`].
    #[inline]
    pub const fn executor_key(self) -> usize {
        self.executor
    }
}

impl AdmissionPriority {
    /// Stable lowercase name used in reports.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Tuning => "tuning",
        }
    }

    /// True for production work.
    #[inline]
    pub const fn is_production(self) -> bool {
        matches!(self, Self::Production)
    }
}

impl AdmissionRequest {
    /// A request of `requested` workers (counting the caller) for `client` at `priority`.
    #[inline]
    pub const fn new(client: ClientId, requested: usize, priority: AdmissionPriority) -> Self {
        Self {
            client,
            requested,
            priority,
            preferred_numa: None,
        }
    }

    /// Sets a soft NUMA-node preference; workers on other or unknown nodes remain eligible.
    #[inline]
    #[must_use]
    pub const fn with_preferred_numa(mut self, node: Option<u32>) -> Self {
        self.preferred_numa = node;
        self
    }

    /// Preferred NUMA node, when set.
    #[inline]
    pub const fn preferred_numa(self) -> Option<u32> {
        self.preferred_numa
    }

    /// Client making the request.
    #[inline]
    pub const fn client(self) -> ClientId {
        self.client
    }

    /// Workers requested, counting the calling thread.
    #[inline]
    pub const fn requested(self) -> usize {
        self.requested
    }

    /// Priority class of the request.
    #[inline]
    pub const fn priority(self) -> AdmissionPriority {
        self.priority
    }
}

#[cfg(test)]
static PROCESS_WIDE_RMW: AtomicUsize = AtomicUsize::new(0);

/// Process-wide admission/share RMW count. Test builds only.
#[cfg(test)]
#[inline]
pub(crate) fn process_wide_rmw_count() -> usize {
    PROCESS_WIDE_RMW.load(Ordering::Relaxed)
}

/// Clears the test-only process-wide RMW counter.
#[cfg(test)]
#[inline]
pub(crate) fn reset_process_wide_rmw_count() {
    PROCESS_WIDE_RMW.store(0, Ordering::Relaxed);
}

#[cfg(test)]
#[inline]
pub(crate) fn note_process_rmw() {
    PROCESS_WIDE_RMW.fetch_add(1, Ordering::Relaxed);
}

pub(in crate::runtime) fn init_process_cap() {
    static INITIALIZED: Once = Once::new();
    INITIALIZED.call_once(|| {
        let profile = HardwareProfile::process();
        let cap = profile
            .preferred_workers(PlacementPreference::Logical)
            .max(1) as usize;
        publish_process_cap(cap);
    });
}

pub(in crate::runtime) fn publish_process_cap(cap: usize) {
    // Desired policy. Reserved and active may stay above it while grants drain.
    ADMISSION_CAP.store(cap.max(1), Ordering::SeqCst);
}

pub(in crate::runtime) fn reserve_persistent(want: usize) -> usize {
    if want == 0 {
        return 0;
    }

    loop {
        let cap = ADMISSION_CAP.load(Ordering::Acquire);
        let reserved = ADMISSION_RESERVED.load(Ordering::Acquire);

        if reserved >= cap {
            return 0;
        }

        let add = want.min(cap - reserved);
        if ADMISSION_RESERVED
            .compare_exchange(
                reserved,
                reserved + add,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return add;
        }
    }
}

pub(in crate::runtime) fn reserve_exclusive(want: usize) -> Result<usize, TensorError> {
    loop {
        let cap = ADMISSION_CAP.load(Ordering::Acquire).max(1);
        let reserved = ADMISSION_RESERVED.load(Ordering::Acquire);
        let active = ADMISSION_ACTIVE.load(Ordering::Acquire);
        let held = reserved.max(active);

        if held + want > cap {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "isolated executor cannot reserve the requested CPU capacity",
            ));
        }

        if ADMISSION_RESERVED
            .compare_exchange(
                reserved,
                reserved + want,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Ok(want);
        }
    }
}

pub(in crate::runtime) fn release_persistent(count: usize) {
    if count > 0 {
        ADMISSION_RESERVED.fetch_sub(count, Ordering::AcqRel);
    }
}

pub(in crate::runtime) fn try_active(count: usize) -> bool {
    admit_units(&ADMISSION_ACTIVE, count)
}

pub(in crate::runtime) fn try_admit_callers(count: usize) -> bool {
    admit_units(&ADMISSION_CALLERS, count)
}

fn admit_units(counter: &AtomicUsize, count: usize) -> bool {
    if count == 0 {
        return true;
    }

    let cap = ADMISSION_CAP.load(Ordering::Acquire).max(1);
    for _ in 0..8 {
        let mine = counter.load(Ordering::SeqCst);
        let used = ADMISSION_CALLERS
            .load(Ordering::SeqCst)
            .saturating_add(ADMISSION_ACTIVE.load(Ordering::SeqCst));

        if used.saturating_add(count) > cap {
            return false;
        }

        if counter
            .compare_exchange(mine, mine + count, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            continue;
        }

        #[cfg(test)]
        note_process_rmw();

        let used = ADMISSION_CALLERS
            .load(Ordering::SeqCst)
            .saturating_add(ADMISSION_ACTIVE.load(Ordering::SeqCst));
        if used > cap {
            // A waiter that saw this transient unit as used may have parked.
            counter.fetch_sub(count, Ordering::SeqCst);
            wake_budget_after();
            continue;
        }

        return true;
    }
    false
}

// Waiters publish (`PUBLISHED_WAITERS`) then recheck free units and idle
// slots; releasers free a unit or idle a slot then load `PUBLISHED_WAITERS`.
// That store-then-load handshake on different atomics misses wakes under
// acquire/release; every access on both sides is SeqCst. On x86 SeqCst loads
// are plain loads and these RMWs are already locked, so the steady path pays
// nothing extra.
pub(in crate::runtime) fn free_budget_units() -> usize {
    let cap = ADMISSION_CAP.load(Ordering::Acquire).max(1);
    let used = ADMISSION_CALLERS
        .load(Ordering::SeqCst)
        .saturating_add(ADMISSION_ACTIVE.load(Ordering::SeqCst));

    cap.saturating_sub(used)
}

pub(in crate::runtime) fn release_active(count: usize) {
    if count > 0 {
        #[cfg(test)]
        note_process_rmw();
        ADMISSION_ACTIVE.fetch_sub(count, Ordering::SeqCst);
        wake_budget_after();
    }
}

pub(in crate::runtime) fn uncount_callers(count: usize) {
    if count > 0 {
        #[cfg(test)]
        note_process_rmw();
        ADMISSION_CALLERS.fetch_sub(count, Ordering::SeqCst);
    }
}

#[inline]
pub(in crate::runtime) fn published_waiters() -> usize {
    PUBLISHED_WAITERS.load(Ordering::SeqCst)
}

pub(in crate::runtime) fn wake_budget_after() {
    if published_waiters() == 0 {
        return;
    }

    #[cfg(test)]
    note_process_rmw();
    ADMISSION_READERS.fetch_add(1, Ordering::SeqCst);

    for slot in &ADMISSION_TABLE {
        let pointer = slot.load(Ordering::SeqCst);
        if pointer.is_null() {
            continue;
        }

        // SAFETY: register publishes the address only after the executor Arc
        // owns `Admission`. Drop unregisters, then waits until readers are zero.
        unsafe { (*pointer).wake_budget() };
    }

    ADMISSION_READERS.fetch_sub(1, Ordering::SeqCst);
}

/// Publishes `admission` for cross-executor budget wakes.
///
/// # Errors
///
/// [`ErrorKind::Catalog`] when all `ADMISSIONS` slots hold live executors; an
/// unpublished executor's waiters would miss wakes from other executors.
pub(in crate::runtime) fn register_admission(
    admission: *const Admission,
) -> Result<(), TensorError> {
    let pointer = admission.cast_mut();

    for slot in &ADMISSION_TABLE {
        if slot
            .compare_exchange(ptr::null_mut(), pointer, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Ok(());
        }
    }

    Err(TensorError::new(
        ErrorKind::Catalog,
        "too many live CPU executors; at most 256 may exist at once",
    ))
}

pub(in crate::runtime) fn unregister_admission(admission: *const Admission) {
    let pointer = admission.cast_mut();

    for slot in &ADMISSION_TABLE {
        let _ = slot.compare_exchange(pointer, ptr::null_mut(), Ordering::SeqCst, Ordering::SeqCst);
    }

    while ADMISSION_READERS.load(Ordering::SeqCst) != 0 {
        thread::yield_now();
    }
}

thread_local! {
    static IN_CPU_WORKER: Cell<bool> = const { Cell::new(false) };
    static WORKER_RANK: Cell<usize> = const { Cell::new(usize::MAX) };
    static WORKER_STATE: Cell<*const ()> = const { Cell::new(ptr::null()) };
    static WORKER_INDEX: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[cfg(feature = "parallel")]
pub(in crate::runtime) fn mark_cpu_worker(active: bool, rank: usize) {
    IN_CPU_WORKER.set(active);
    WORKER_RANK.set(if active { rank } else { usize::MAX });

    if !active {
        WORKER_STATE.set(ptr::null());
        WORKER_INDEX.set(usize::MAX);
    }
}

#[cfg(feature = "parallel")]
pub(in crate::runtime) fn mark_cpu_worker_slot(state: *const (), index: usize, rank: usize) {
    mark_cpu_worker(true, rank);
    WORKER_STATE.set(state);
    WORKER_INDEX.set(index);
}

pub(in crate::runtime) fn current_worker() -> Option<(*const (), usize)> {
    let state = WORKER_STATE.get();
    if state.is_null() {
        None
    } else {
        Some((state, WORKER_INDEX.get()))
    }
}

pub(crate) fn in_cpu_worker() -> bool {
    IN_CPU_WORKER.get()
}
