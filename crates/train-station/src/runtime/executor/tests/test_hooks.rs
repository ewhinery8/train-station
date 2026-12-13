//! Test-only inspection and fault-injection hooks for [`CpuExecutor`].

use std::sync::atomic::Ordering;

use super::super::CpuExecutor;
use crate::runtime::admission::ClientId;
#[cfg(feature = "parallel")]
use crate::runtime::hardware::PlacementClass;

impl CpuExecutor {
    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn inject_spawn_failure(&self, fail: bool) {
        self.inner.spawn_fail.store(fail, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn inject_pin_failure(&self, fail: bool) {
        self.inner.pin_fail.store(fail, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn hold_close(&self, hold: bool) {
        self.inner.close_hold.store(hold, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn hold_rebind(&self, hold: bool) {
        self.inner.rebind_hold.store(hold, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn worker_life(&self, index: usize) -> u8 {
        self.inner.workers[index].life.load(Ordering::Acquire)
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn worker_pins(&self, index: usize) -> (u32, u32, bool, bool) {
        let worker = &self.inner.workers[index];
        (
            worker.requested_cpu.load(Ordering::Acquire),
            worker.pin_cpu.load(Ordering::Acquire),
            worker.pin_ok.load(Ordering::Acquire),
            worker.admit.load(Ordering::Acquire),
        )
    }

    #[cfg(test)]
    pub(in crate::runtime) fn set_process_policy(&self, cap: usize) {
        crate::runtime::admission::publish_process_cap(cap);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn rebind_worker(&self, index: usize, cpu: u32) {
        self.inner
            .rebind_worker(index, (cpu, PlacementClass::PhysicalCore));
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn hold_reconcile(&self, hold: bool) {
        if hold {
            self.inner.reconcile_sampled.store(false, Ordering::Release);
        }
        self.inner.reconcile_hold.store(hold, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn reconcile_is_sampled(&self) -> bool {
        self.inner.reconcile_sampled.load(Ordering::Acquire)
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn hold_eligibility(&self, hold: bool) {
        if hold {
            self.inner
                .eligibility_sampled
                .store(false, Ordering::Release);
        }
        self.inner.eligibility_hold.store(hold, Ordering::Release);
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn eligibility_is_sampled(&self) -> bool {
        self.inner.eligibility_sampled.load(Ordering::Acquire)
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(in crate::runtime) fn set_local_cap_for_test(&self, cap: usize) {
        let cap = cap.max(1).min(self.inner.workers.len());
        self.inner.local_cap.store(cap, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(in crate::runtime) fn reservation_coverage(&self) -> (usize, usize, usize) {
        let (reserved, held) = self.inner.account_parts();
        let live = self
            .inner
            .workers
            .iter()
            .filter(|worker| {
                let life = worker.life.load(Ordering::Acquire);
                life == super::super::workers::LIFE_LIVE
                    || life == super::super::workers::LIFE_STARTING
            })
            .count();

        (reserved, held, live)
    }

    #[cfg(test)]
    pub(in crate::runtime) fn helper_activity(&self) -> (usize, u64, u64) {
        let mut wakes = 0u64;
        let mut slots = 0u64;

        for worker in self.inner.workers.iter() {
            // A stop or retire bumps `wake`; a published job counts when its helper takes it.
            wakes = wakes
                .wrapping_add(worker.wake.load(Ordering::Acquire))
                .wrapping_add(worker.taken.load(Ordering::Acquire));
            slots = slots.wrapping_add(u64::from(worker.slot_state.load(Ordering::Acquire)));
        }

        (self.started_worker_count(), wakes, slots)
    }

    #[cfg(test)]
    pub(in crate::runtime) fn force_idle_generation(&self, client: ClientId, generation: u64) {
        self.inner
            .admission
            .force_idle_generation(client, generation);
    }
}
