//! Worker spawn, verified pinning, capacity, and topology refresh.
//!
//! Retirement closes admission with a `SeqCst` `LIVE → RETIRING` exchange before
//! waiting for `occupied` and an empty job slot. A grant that already stored
//! `occupied` and observed `LIVE` stays runnable until it unoccupies. Rebind
//! keeps the same thread and publishes `pin_cpu` only after `pin_thread` returns.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::{self, ThreadId};
#[cfg(feature = "parallel")]
use std::time::{Duration, Instant};

use super::state::ExecutorState;
use super::workers::{LIFE_EMPTY, LIFE_LIVE, LIFE_RETIRING, LIFE_STARTING, WorkerSet};
use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::{ClientId, publish_process_cap};
#[cfg(feature = "parallel")]
use crate::runtime::executor::worker_loop::{stopping, worker_main};
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::StatePtr;
use crate::runtime::{AffinityPolicy, HardwareProfile, PlacementClass, PlacementPreference};

impl ExecutorState {
    pub(super) fn ensure_index(self: &Arc<Self>, index: usize) -> Result<(), TensorError> {
        if index >= self.workers.len() {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "cpu worker index is outside the executor slot table",
            ));
        }

        loop {
            let life = self.workers[index].life.load(Ordering::Acquire);
            match life {
                LIFE_LIVE => {
                    if self.workers[index].retire.load(Ordering::Acquire) {
                        return Err(TensorError::new(
                            ErrorKind::Execution,
                            "cpu worker retired before the grant was published",
                        ));
                    }
                    return Ok(());
                }
                LIFE_EMPTY => return self.spawn(index),
                LIFE_RETIRING
                    if self.workers[index].occupied.load(Ordering::SeqCst)
                        && !self.workers[index].retire.load(Ordering::SeqCst) =>
                {
                    return Ok(());
                }
                LIFE_STARTING | LIFE_RETIRING => {
                    thread::yield_now();
                    continue;
                }
                _ => return Ok(()),
            }
        }
    }

    pub(super) fn ensure_set(self: &Arc<Self>, workers: WorkerSet) -> Result<(), TensorError> {
        for index in workers.iter() {
            self.ensure_index(index)?;
        }
        Ok(())
    }

    fn spawn(self: &Arc<Self>, index: usize) -> Result<(), TensorError> {
        let worker = &self.workers[index];
        if worker
            .life
            .compare_exchange(
                LIFE_EMPTY,
                LIFE_STARTING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return self.ensure_index(index);
        }

        if !self.hold_worker(index) {
            worker.life.store(LIFE_EMPTY, Ordering::Release);
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "cpu worker persistent reservation is exhausted",
            ));
        }

        #[cfg(feature = "parallel")]
        let started = self.spawn_thread(index);
        #[cfg(not(feature = "parallel"))]
        let started = self.reject_spawn(index);
        if let Err(error) = started {
            self.unhold_worker(index);
            self.reconcile_account();
            return Err(error);
        }

        Ok(())
    }

    #[cfg(not(feature = "parallel"))]
    fn reject_spawn(&self, index: usize) -> Result<(), TensorError> {
        self.workers[index]
            .life
            .store(LIFE_EMPTY, Ordering::Release);
        Err(super::library_helpers_missing())
    }

    #[cfg(feature = "parallel")]
    fn spawn_thread(self: &Arc<Self>, index: usize) -> Result<(), TensorError> {
        let worker = &self.workers[index];
        #[cfg(test)]
        if self.spawn_fail.load(Ordering::Acquire) {
            worker.life.store(LIFE_EMPTY, Ordering::Release);
            return Err(TensorError::new(
                ErrorKind::Execution,
                "injected cpu worker spawn failure",
            ));
        }

        let assignment = self.assign(index);
        worker.requested_cpu.store(assignment.0, Ordering::Release);
        worker.pin_cpu.store(assignment.0, Ordering::Release);
        worker
            .placement
            .store(assignment.1 as u8, Ordering::Release);
        worker.ready.store(false, Ordering::Release);
        worker.pin_ok.store(false, Ordering::Release);
        worker.retire.store(false, Ordering::Release);

        let state = StatePtr(Arc::as_ptr(self));
        let handle = thread::Builder::new()
            .name(format!("ts-cpu-{index}"))
            .stack_size(super::workers::WORKER_STACK_BYTES)
            .spawn(move || worker_main(state, index))
            .map_err(|error| {
                worker.life.store(LIFE_EMPTY, Ordering::Release);
                TensorError::new(ErrorKind::Execution, error.to_string())
            })?;

        // SAFETY: this slot is STARTING exclusively until LIVE or rollback.
        unsafe {
            *worker.thread.get() = Some(handle.thread().clone());
            *worker.join.get() = Some(handle);
        }

        self.finish_start(index)
    }

    #[cfg(feature = "parallel")]
    fn finish_start(&self, index: usize) -> Result<(), TensorError> {
        let worker = &self.workers[index];
        let deadline = Instant::now() + Duration::from_secs(5);

        while !worker.ready.load(Ordering::Acquire) {
            if stopping(self, worker) || Instant::now() > deadline {
                break;
            }
            thread::yield_now();
        }

        let required = self.options.affinity() == AffinityPolicy::Required;
        let failed = !worker.ready.load(Ordering::Acquire)
            || worker.retire.load(Ordering::Acquire)
            || (required && !worker.pin_ok.load(Ordering::Acquire));

        if failed {
            worker.retire.store(true, Ordering::Release);
            worker.wake.fetch_add(1, Ordering::Release);
            self.unpark_owned(index);
            self.join_index(index);
            return Err(TensorError::new(
                if required {
                    ErrorKind::Catalog
                } else {
                    ErrorKind::Execution
                },
                if required {
                    "required CPU pinning failed for a worker"
                } else {
                    "cpu worker failed to start"
                },
            ));
        }

        worker.life.store(LIFE_LIVE, Ordering::Release);
        Ok(())
    }

    pub(super) fn started_ids(&self) -> Vec<ThreadId> {
        let mut ids = Vec::new();

        for worker in self.workers.iter() {
            worker.readers.fetch_add(1, Ordering::SeqCst);

            if worker.life.load(Ordering::SeqCst) != LIFE_LIVE
                || !worker.ready.load(Ordering::Acquire)
            {
                worker.readers.fetch_sub(1, Ordering::SeqCst);
                continue;
            }

            // SAFETY: LIVE reader lease; join waits for readers before clearing.
            if let Some(id) = unsafe { *worker.thread_id.get() } {
                ids.push(id);
            }

            worker.readers.fetch_sub(1, Ordering::SeqCst);
        }

        ids
    }

    pub(super) fn set_capacity(&self, workers: usize) -> Result<(), TensorError> {
        let workers = workers.min(self.workers.len()).max(1);
        let old = self.local_cap.swap(workers, Ordering::SeqCst);

        if workers < old {
            self.drain_retire(workers);
        } else if workers > old {
            self.admission.wake_placement();
        }

        self.reconcile_account();
        Ok(())
    }

    fn drain_retire(&self, keep: usize) {
        for index in keep..self.workers.len() {
            self.close_index(index);
        }
    }

    fn close_index(&self, index: usize) {
        let worker = &self.workers[index];
        loop {
            if index < self.local_cap.load(Ordering::SeqCst) {
                return;
            }

            match worker.life.load(Ordering::SeqCst) {
                LIFE_EMPTY => {
                    if worker.occupied.load(Ordering::SeqCst) {
                        thread::yield_now();
                        continue;
                    }
                    return;
                }
                LIFE_STARTING | LIFE_RETIRING => thread::yield_now(),
                LIFE_LIVE => {
                    if worker
                        .life
                        .compare_exchange(
                            LIFE_LIVE,
                            LIFE_RETIRING,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        self.finish_close(index);
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    fn finish_close(&self, index: usize) {
        let worker = &self.workers[index];
        #[cfg(test)]
        while self.close_hold.load(Ordering::Acquire) {
            thread::yield_now();
        }

        loop {
            let busy = worker.occupied.load(Ordering::SeqCst)
                || worker.slot_state.load(Ordering::SeqCst) != 0;
            let rebound = worker.rebinders.load(Ordering::SeqCst) != 0;

            if index < self.local_cap.load(Ordering::SeqCst) && !busy && !rebound {
                worker.life.store(LIFE_LIVE, Ordering::SeqCst);
                self.admission.wake_placement();
                return;
            }

            if !busy && !rebound {
                break;
            }

            thread::yield_now();
        }

        if index < self.local_cap.load(Ordering::SeqCst) {
            worker.life.store(LIFE_LIVE, Ordering::SeqCst);
            self.admission.wake_placement();
            return;
        }

        worker.retire.store(true, Ordering::SeqCst);
        worker.wake.fetch_add(1, Ordering::Release);
        self.unpark_owned(index);
        self.join_index(index);
    }

    pub(super) fn refresh_topology(&self) -> Result<(), TensorError> {
        if self
            .refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }

        let result = self.refresh_body();
        self.refreshing.store(false, Ordering::Release);
        result
    }

    fn refresh_body(&self) -> Result<(), TensorError> {
        let detected = HardwareProfile::refresh_process();

        publish_process_cap(
            detected
                .preferred_workers(PlacementPreference::Logical)
                .max(1) as usize,
        );

        let mut profile = detected;
        if let Some(cpus) = self.options.allowed_cpus() {
            profile = profile.restrict(cpus)?;
        }

        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        profile = profile.with_epoch(epoch);
        let snapshot = self.install_profile(profile);

        let mut cap = snapshot.preferred_workers(self.options.placement()) as usize;
        cap = cap.max(1).min(self.workers.len());
        if let Some(max) = self.options.max_workers() {
            cap = cap.min(max as usize).max(1);
        }

        let _ = self.set_capacity(cap);
        self.rebind_workers(&snapshot);
        self.admission.refresh_home_mask(self);

        Ok(())
    }

    fn rebind_workers(&self, profile: &HardwareProfile) {
        let cap = self.local_cap.load(Ordering::SeqCst);
        for index in 0..cap {
            let (cpu, class) = self.assign_from(profile, index);
            self.rebind_worker(index, (cpu, class));
        }
    }

    pub(super) fn rebind_worker(&self, index: usize, target: (u32, PlacementClass)) {
        let (cpu, class) = target;
        let worker = &self.workers[index];
        worker.requested_cpu.store(cpu, Ordering::Release);

        if worker.life.load(Ordering::SeqCst) != LIFE_LIVE {
            return;
        }

        if worker.pin_cpu.load(Ordering::Acquire) == cpu && worker.pin_ok.load(Ordering::Acquire) {
            return;
        }

        worker.rebinders.fetch_add(1, Ordering::SeqCst);
        worker.admit.store(false, Ordering::SeqCst);
        if worker.life.load(Ordering::SeqCst) != LIFE_LIVE {
            self.abort_rebind(index);
            return;
        }

        #[cfg(test)]
        while self.rebind_hold.load(Ordering::Acquire) {
            thread::yield_now();
        }

        while worker.occupied.load(Ordering::SeqCst)
            || worker.slot_state.load(Ordering::SeqCst) != 0
        {
            if worker.life.load(Ordering::SeqCst) != LIFE_LIVE {
                break;
            }
            thread::yield_now();
        }

        if worker.life.load(Ordering::SeqCst) != LIFE_LIVE {
            self.abort_rebind(index);
            return;
        }

        let pinned = self.pin_live_worker(index, cpu);
        if worker.life.load(Ordering::SeqCst) != LIFE_LIVE {
            self.abort_rebind(index);
            return;
        }

        self.finish_rebind(index, (pinned, cpu, class));
    }

    fn abort_rebind(&self, index: usize) {
        let worker = &self.workers[index];
        worker.admit.store(true, Ordering::SeqCst);
        worker.rebinders.fetch_sub(1, Ordering::SeqCst);
        self.admission.wake_placement();
    }

    fn pin_live_worker(&self, index: usize, cpu: u32) -> bool {
        let worker = &self.workers[index];
        worker.readers.fetch_add(1, Ordering::SeqCst);
        let live = worker.life.load(Ordering::SeqCst) == LIFE_LIVE
            && !worker.retire.load(Ordering::SeqCst);

        if !live {
            worker.readers.fetch_sub(1, Ordering::SeqCst);
            return false;
        }

        // SAFETY: reader lease precedes the retire/join clear of this pthread id.
        let thread = worker.pthread.load(Ordering::Acquire);
        let pinned = if thread == 0
            || cpu == u32::MAX
            || self.options.affinity() == AffinityPolicy::Unpinned
        {
            false
        } else {
            matches!(HardwareProfile::pin_thread(thread, cpu), Ok(true))
        };

        worker.readers.fetch_sub(1, Ordering::SeqCst);
        pinned
    }

    fn finish_rebind(&self, index: usize, outcome: (bool, u32, PlacementClass)) {
        let (pinned, cpu, class) = outcome;
        let worker = &self.workers[index];

        if pinned {
            worker.pin_cpu.store(cpu, Ordering::Release);
            worker.placement.store(class as u8, Ordering::Release);
            worker.pin_ok.store(true, Ordering::Release);
        }

        worker.admit.store(true, Ordering::SeqCst);
        worker.rebinders.fetch_sub(1, Ordering::SeqCst);
        self.admission.wake_placement();
    }

    pub(super) fn eligible(&self, client: ClientId) -> WorkerSet {
        // SeqCst pairs with `set_capacity`'s swap and `wake_placement` gate.
        let cap = self
            .local_cap
            .load(Ordering::SeqCst)
            .min(self.workers.len());
        let restricted = self.admission.cpu_restricted(client);
        let mask = restricted.then(|| self.admission.cpu_mask(client));
        let mut set = WorkerSet::empty();

        for index in 0..cap {
            if self.workers[index].life.load(Ordering::Acquire) == LIFE_RETIRING {
                continue;
            }

            if let Some(mask) = &mask {
                let cpu = self.assigned_cpu(index);
                if cpu == u32::MAX || !mask.contains(cpu) {
                    continue;
                }

                let worker = &self.workers[index];
                if worker.life.load(Ordering::Acquire) == LIFE_LIVE
                    && (!worker.pin_ok.load(Ordering::Acquire)
                        || worker.placement_class() == PlacementClass::Unpinned)
                    && self.admission.client_affinity(client) == AffinityPolicy::Required
                {
                    continue;
                }

                if worker.life.load(Ordering::Acquire) == LIFE_LIVE
                    && worker.placement_class() == PlacementClass::Unpinned
                {
                    continue;
                }
            }

            set.insert(index);
        }

        set
    }

    /// Placement after the caller owns `workers`. `Ok(false)` means retry; `Err` rejects.
    pub(super) fn confirm_placement(
        &self,
        client: ClientId,
        workers: WorkerSet,
    ) -> Result<bool, TensorError> {
        let restricted = self.admission.cpu_restricted(client);
        let required = self.admission.client_affinity(client) == AffinityPolicy::Required;

        if !restricted && !required {
            return Ok(true);
        }

        let mask = restricted.then(|| self.admission.cpu_mask(client));

        for index in workers.iter() {
            let worker = &self.workers[index];
            if !worker.admit.load(Ordering::SeqCst) {
                return Ok(false);
            }

            let pin_ok = worker.pin_ok.load(Ordering::SeqCst);
            let cpu = worker.pin_cpu.load(Ordering::SeqCst);

            if required && !pin_ok {
                return Err(TensorError::catalog(
                    "required CPU pinning failed for a worker",
                ));
            }

            if restricted && (!pin_ok || worker.placement_class() == PlacementClass::Unpinned) {
                return Err(TensorError::catalog(
                    "CPU worker placement is not verified for this client",
                ));
            }

            if let Some(mask) = &mask
                && (cpu == u32::MAX || !mask.contains(cpu))
            {
                return Ok(false);
            }
        }

        Ok(true)
    }

    #[cfg(test)]
    pub(super) fn pause_after_eligibility_sample(&self) {
        if !self.eligibility_hold.load(Ordering::Acquire) {
            return;
        }
        self.eligibility_sampled.store(true, Ordering::Release);
        while self.eligibility_hold.load(Ordering::Acquire) {
            thread::yield_now();
        }
    }
}
