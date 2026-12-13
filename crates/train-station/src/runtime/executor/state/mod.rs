//! Shared executor state: worker slots, the hardware profile, and capacity accounting.

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread;

use crate::error::TensorError;
use crate::runtime::admission::{
    Admission, register_admission, release_persistent, reserve_persistent,
};
use crate::runtime::executor::client_constraints::ClientConstraints;
use crate::runtime::executor::worker::Worker;
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::LIFE_LIVE;
use crate::runtime::executor::workers::{
    DormantSpec, LIFE_RETIRING, ReaderCount, SLOT_EMPTY, WorkerSet, pack_account, placement_class,
    saturating_u32, units, unpack_account,
};
use crate::runtime::hardware::{
    CpuExecutionOptions, HardwareProfile, HardwareSnapshot, PlacementClass, PlacementPreference,
};

/// A value on cache lines of its own (two: adjacent-line prefetchers pair lines).
#[repr(align(128))]
pub(in crate::runtime) struct Apart<T>(pub(in crate::runtime) T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Polls for a finished rank's slot to empty before the caller yields its time slice.
const DRAIN_POLLS: u32 = 256;

pub(in crate::runtime) struct ExecutorState {
    pub(in crate::runtime) options: CpuExecutionOptions,
    pub(in crate::runtime) profile: AtomicPtr<HardwareProfile>,
    pub(in crate::runtime) snapshot_readers: ReaderCount,
    pub(in crate::runtime) epoch: AtomicU64,
    pub(in crate::runtime) refreshing: AtomicBool,
    /// Polled by every idle helper, so it shares no cache line with the words callers
    /// write for each launch.
    pub(in crate::runtime) shutdown: Apart<AtomicBool>,
    pub(in crate::runtime) local_cap: AtomicUsize,
    /// Low 32 bits are reserved process units; high 32 bits are held workers.
    /// Startup and release CAS this word together, so a shrink cannot commit a
    /// reserved count that ignored a hold which already landed.
    pub(in crate::runtime) account: AtomicU64,
    pub(in crate::runtime) workers: Box<[Worker]>,
    pub(in crate::runtime) admission: Admission,
    pub(super) client_constraints: ClientConstraints,
    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) spawn_fail: AtomicBool,
    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) pin_fail: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) close_hold: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) rebind_hold: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) reconcile_hold: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) reconcile_sampled: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) eligibility_hold: AtomicBool,
    #[cfg(test)]
    pub(in crate::runtime) eligibility_sampled: AtomicBool,
}

impl ExecutorState {
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::error::ErrorKind::Catalog) when the process already has the
    /// maximum number of live executors or instance identities are exhausted. Dropping the
    /// unpublished state returns `persistent`.
    pub(in crate::runtime) fn dormant(spec: DormantSpec) -> Result<Arc<Self>, TensorError> {
        let slots = spec.slots.clamp(1, 256);
        let cap = spec.cap.clamp(1, slots);
        let workers = (0..slots).map(|_| Worker::new()).collect();
        let admission = Admission::new(slots);
        admission.install_home(&spec.options, cap);

        let state = Arc::new(Self {
            options: spec.options,
            profile: AtomicPtr::new(Arc::into_raw(Arc::new(spec.profile)).cast_mut()),
            snapshot_readers: ReaderCount(AtomicUsize::new(0)),
            epoch: AtomicU64::new(0),
            refreshing: AtomicBool::new(false),
            shutdown: Apart(AtomicBool::new(false)),
            local_cap: AtomicUsize::new(cap),
            account: AtomicU64::new(pack_account(saturating_u32(spec.persistent), 0)),
            workers,
            admission,
            client_constraints: ClientConstraints::new(),
            #[cfg(all(test, feature = "parallel"))]
            spawn_fail: AtomicBool::new(false),
            #[cfg(all(test, feature = "parallel"))]
            pin_fail: AtomicBool::new(false),
            #[cfg(test)]
            close_hold: AtomicBool::new(false),
            #[cfg(test)]
            rebind_hold: AtomicBool::new(false),
            #[cfg(test)]
            reconcile_hold: AtomicBool::new(false),
            #[cfg(test)]
            reconcile_sampled: AtomicBool::new(false),
            #[cfg(test)]
            eligibility_hold: AtomicBool::new(false),
            #[cfg(test)]
            eligibility_sampled: AtomicBool::new(false),
        });

        state.admission.bind()?;
        register_admission(ptr::from_ref(&state.admission))?;
        Ok(state)
    }

    /// Shared snapshot. Four shared-line RMWs (reader count and `Arc` strong
    /// count); per-op callers use the epoch-keyed `Runtime` cache instead.
    pub(in crate::runtime) fn load_profile(&self) -> HardwareSnapshot {
        #[cfg(test)]
        crate::runtime::admission::note_process_rmw();

        // A single total order pairs reader entry with the writer's swap/drain:
        // either the writer observes this reader or this reader sees the new Arc.
        self.snapshot_readers.0.fetch_add(1, Ordering::SeqCst);
        let ptr = self.profile.load(Ordering::SeqCst);
        debug_assert!(!ptr.is_null());

        // SAFETY: snapshot_readers delays reclamation until increment_strong_count completes.
        unsafe {
            Arc::increment_strong_count(ptr);
            self.snapshot_readers.0.fetch_sub(1, Ordering::SeqCst);
            HardwareSnapshot::from_arc(Arc::from_raw(ptr))
        }
    }

    pub(in crate::runtime) fn install_profile(&self, profile: HardwareProfile) -> HardwareSnapshot {
        let snapshot = HardwareSnapshot::from_arc(Arc::new(profile));
        let raw = Arc::into_raw(snapshot.arc()).cast_mut();
        let old = self.profile.swap(raw, Ordering::SeqCst);

        while self.snapshot_readers.0.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }

        if !old.is_null() {
            // SAFETY: readers drained; this drops only the executor's Arc, not outstanding
            // snapshots.
            unsafe {
                drop(Arc::from_raw(old));
            }
        }

        snapshot
    }

    pub(in crate::runtime) fn occupy_set(
        &self,
        want: usize,
        eligible: WorkerSet,
    ) -> Option<WorkerSet> {
        let cap = self.local_cap.load(Ordering::SeqCst);
        let mut got = WorkerSet::empty();

        for index in 0..self.workers.len() {
            if got.count() == want {
                break;
            }

            if index >= cap || !eligible.contains(index) {
                continue;
            }

            if self.workers[index]
                .occupied
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                let life = self.workers[index].life.load(Ordering::SeqCst);
                let closed = !self.workers[index].admit.load(Ordering::SeqCst)
                    || life == LIFE_RETIRING
                    || index >= self.local_cap.load(Ordering::SeqCst);

                if closed {
                    self.workers[index].occupied.store(false, Ordering::SeqCst);
                    continue;
                }

                got.insert(index);
            }
        }

        if got.count() == want {
            Some(got)
        } else {
            self.unoccupy(got);
            None
        }
    }

    /// Frees occupied workers and wakes this executor's waiters: a placement
    /// waiter whose occupy CAS saw one of them taken may have parked.
    pub(in crate::runtime) fn unoccupy(&self, set: WorkerSet) {
        if set.count() == 0 {
            return;
        }

        for index in set.iter() {
            self.workers[index].occupied.store(false, Ordering::SeqCst);
        }

        self.admission.wake_placement();
    }

    pub(in crate::runtime) fn grow_reservation(&self, want: usize) {
        let want = saturating_u32(want);
        loop {
            let word = self.account.load(Ordering::SeqCst);
            let (reserved, held) = unpack_account(word);

            if reserved >= want {
                return;
            }

            let extra = reserve_persistent(units(want - reserved));
            if extra == 0 {
                return;
            }

            let new_reserved = reserved.saturating_add(saturating_u32(extra));
            if self
                .account
                .compare_exchange(
                    word,
                    pack_account(new_reserved, held),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                return;
            }

            release_persistent(extra);
        }
    }

    pub(in crate::runtime) fn reserved_units(&self) -> usize {
        units(unpack_account(self.account.load(Ordering::SeqCst)).0)
    }

    #[cfg(test)]
    pub(in crate::runtime) fn account_parts(&self) -> (usize, usize) {
        let (reserved, held) = unpack_account(self.account.load(Ordering::SeqCst));
        (units(reserved), units(held))
    }

    /// Claim one held unit for `index`. The bit and the packed word move together:
    /// a failed word CAS drops the bit and any process units reserved for that attempt.
    pub(in crate::runtime) fn hold_worker(&self, index: usize) -> bool {
        let worker = &self.workers[index];
        if worker.held.swap(true, Ordering::SeqCst) {
            return true;
        }

        if self.note_held_increase() {
            return true;
        }

        worker.held.store(false, Ordering::SeqCst);
        false
    }

    pub(in crate::runtime) fn unhold_worker(&self, index: usize) {
        if !self.workers[index].held.swap(false, Ordering::SeqCst) {
            return;
        }
        self.note_held_decrease();
    }

    fn note_held_increase(&self) -> bool {
        loop {
            let word = self.account.load(Ordering::SeqCst);
            let (reserved, held) = unpack_account(word);
            let new_held = held.saturating_add(1);
            let new_reserved = reserved.max(new_held);
            let extra = units(new_reserved - reserved);

            if extra > 0 {
                let got = reserve_persistent(extra);
                if got != extra {
                    release_persistent(got);
                    return false;
                }
            }

            if self
                .account
                .compare_exchange(
                    word,
                    pack_account(new_reserved, new_held),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                return true;
            }

            release_persistent(extra);
        }
    }

    fn note_held_decrease(&self) {
        loop {
            let word = self.account.load(Ordering::SeqCst);
            let (reserved, held) = unpack_account(word);
            let new_held = held.saturating_sub(1);
            let desired = self.desired_units();
            let target = new_held.max(desired.min(reserved));

            if self
                .account
                .compare_exchange(
                    word,
                    pack_account(target, new_held),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                if reserved > target {
                    release_persistent(units(reserved - target));
                }
                return;
            }
        }
    }

    pub(in crate::runtime) fn reconcile_account(&self) {
        loop {
            let word = self.account.load(Ordering::SeqCst);

            #[cfg(test)]
            if self.reconcile_hold.load(Ordering::Acquire) {
                self.reconcile_sampled.store(true, Ordering::Release);
                while self.reconcile_hold.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            }

            if self.account.load(Ordering::SeqCst) != word {
                continue;
            }

            let (reserved, held) = unpack_account(word);
            let desired = self.desired_units();
            let target = held.max(desired.min(reserved));

            if reserved <= target {
                return;
            }

            if self
                .account
                .compare_exchange(
                    word,
                    pack_account(target, held),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                release_persistent(units(reserved - target));
                return;
            }
        }
    }

    fn desired_units(&self) -> u32 {
        saturating_u32(
            self.local_cap
                .load(Ordering::SeqCst)
                .min(self.workers.len())
                .max(1),
        )
    }

    pub(in crate::runtime) fn assigned_cpu(&self, index: usize) -> u32 {
        let stored = self.workers[index].pin_cpu.load(Ordering::Acquire);
        if stored != u32::MAX {
            stored
        } else {
            self.assign(index).0
        }
    }

    pub(in crate::runtime) fn assign(&self, index: usize) -> (u32, PlacementClass) {
        self.assign_from(&self.load_profile(), index)
    }

    pub(in crate::runtime) fn assign_from(
        &self,
        profile: &HardwareProfile,
        index: usize,
    ) -> (u32, PlacementClass) {
        let skip_smt = self.options.placement() == PlacementPreference::PhysicalCores;
        let mut chosen = 0usize;

        for pass in 0..2 {
            for core in profile.cores() {
                if pass == 0 && skip_smt && core.smt_sibling() {
                    continue;
                }

                if pass == 1 && !core.smt_sibling() {
                    continue;
                }

                if chosen == index {
                    let class = if pass == 1 {
                        PlacementClass::Smt
                    } else {
                        placement_class(profile, core.smt_sibling())
                    };
                    return (core.logical(), class);
                }

                chosen += 1;
            }

            if !skip_smt {
                break;
            }
        }

        (u32::MAX, PlacementClass::Unpinned)
    }

    #[cfg(feature = "parallel")]
    pub(in crate::runtime) fn unpark(&self, index: usize) {
        let worker = &self.workers[index];
        worker.readers.fetch_add(1, Ordering::SeqCst);
        let life = worker.life.load(Ordering::SeqCst);
        let open =
            life == LIFE_LIVE || (life == LIFE_RETIRING && !worker.retire.load(Ordering::SeqCst));

        if !open {
            worker.readers.fetch_sub(1, Ordering::SeqCst);
            return;
        }

        // SAFETY: reader lease is taken before observing retire/life; join waits for readers==0.
        let thread = unsafe { (*worker.thread.get()).clone() };
        worker.readers.fetch_sub(1, Ordering::SeqCst);

        if let Some(thread) = thread {
            thread.unpark();
        }
    }

    pub(in crate::runtime) fn unpark_owned(&self, index: usize) {
        let worker = &self.workers[index];
        while worker.readers.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }

        // SAFETY: exclusive STARTING/RETIRING owner; public readers are closed.
        let thread = unsafe { (*worker.thread.get()).clone() };
        if let Some(thread) = thread {
            thread.unpark();
        }
    }

    pub(in crate::runtime) fn drain(&self, workers: WorkerSet) {
        for index in workers.iter() {
            let worker = &self.workers[index];
            // The slot empties a few instructions after its rank reported: poll briefly
            // before giving up the time slice.
            let mut polls = 0u32;
            while worker.slot_state.load(Ordering::Acquire) != SLOT_EMPTY {
                if polls < DRAIN_POLLS {
                    polls += 1;
                    std::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
mod publish;
