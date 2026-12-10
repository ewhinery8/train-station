//! Rank job publication and serial placement on occupied workers.

use std::cell::UnsafeCell;
use std::panic::resume_unwind;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::executor::state::ExecutorState;
use crate::runtime::executor::worker_loop::rank_trampoline;
use crate::runtime::executor::workers::{
    LIFE_LIVE, LIFE_RETIRING, RankFn, RankJob, RankPublish, RankWait, SLOT_EMPTY, SLOT_READY,
    WorkerSet, place_typed,
};

impl ExecutorState {
    pub(in crate::runtime) fn publish<F: Fn(usize) + Sync>(
        &self,
        workers: WorkerSet,
        body: F,
    ) -> Result<(), TensorError> {
        self.publish_ranked(RankPublish {
            workers,
            rank_base: 0,
            caller_rank0: false,
            body,
        })
    }

    pub(in crate::runtime) fn publish_ranked<F: Fn(usize) + Sync>(
        &self,
        plan: RankPublish<F>,
    ) -> Result<(), TensorError> {
        let RankPublish {
            workers,
            rank_base,
            caller_rank0,
            body,
        } = plan;
        let team = workers.count();

        if workers.iter().any(|index| !self.rank_runnable(index)) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "selected CPU worker retired before job publication",
            ));
        }

        let job = RankJob {
            body,
            remaining: AtomicUsize::new(team),
            panicked: AtomicBool::new(false),
            panic_slot: UnsafeCell::new(None),
            owner: thread::current(),
        };

        let run: RankFn = rank_trampoline::<F>;
        let job_ptr = ptr::from_ref(&job).cast::<()>().cast_mut();

        for (offset, index) in workers.iter().enumerate() {
            let worker = &self.workers[index];
            worker
                .slot_rank
                .store(rank_base + offset, Ordering::Relaxed);
            worker.slot_job.store(job_ptr, Ordering::Relaxed);
            worker.slot_run.store(run as *mut (), Ordering::Relaxed);
            worker.slot_state.store(SLOT_READY, Ordering::Release);
        }
        self.wake_posted(workers);

        {
            let _wait = RankWait {
                remaining: &job.remaining,
                state: self,
                workers,
            };
            if caller_rank0 {
                (job.body)(0);
                self.run_unclaimed((workers, rank_base), &job);
            }
        }

        if job.panicked.load(Ordering::Acquire) {
            // SAFETY: remaining is 0 and slots are EMPTY; this thread is the only reader.
            if let Some(payload) = unsafe { (*job.panic_slot.get()).take() } {
                resume_unwind(payload);
            }
        }

        Ok(())
    }

    /// Takes back every rank no helper has started and runs it on the caller.
    ///
    /// A helper that was parked needs a wake-up call's latency before it can start, which
    /// is longer than a small job. The caller has finished rank 0 and would only wait, so
    /// it claims each slot that is still posted exactly as its helper would and does the
    /// rank itself: a launch onto sleeping helpers costs the wake calls, never the wait.
    /// A rank is safe here for the same reason rank 0 is: the caller holds the team.
    fn run_unclaimed<F: Fn(usize) + Sync>(&self, team: (WorkerSet, usize), job: &RankJob<F>) {
        let (workers, rank_base) = team;
        for (offset, index) in workers.iter().enumerate() {
            let slot = &self.workers[index].slot_state;
            // The load keeps a started rank's line shared; only a posted slot is claimed.
            if slot.load(Ordering::Acquire) != SLOT_READY
                || slot
                    .compare_exchange(SLOT_READY, SLOT_EMPTY, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
            {
                continue;
            }

            // Counted before the rank runs, so an unwinding caller still joins the helpers.
            job.remaining.fetch_sub(1, Ordering::AcqRel);
            (job.body)(rank_base + offset);
        }
    }

    /// Unparks the helpers of `workers` that parked before their job was posted.
    ///
    /// The slots are posted with plain stores, so the cache lines of the whole team are
    /// claimed together, and one fence orders every post before the `parked` reads. A
    /// helper sets `parked` before it rechecks its slot, so in the total order of the
    /// two stores and two reads either the helper sees its job or this sees the flag. A
    /// helper that is polling, the common case between two launches, costs one load.
    fn wake_posted(&self, workers: WorkerSet) {
        fence(Ordering::SeqCst);

        for index in workers.iter() {
            if self.workers[index].parked.load(Ordering::SeqCst) {
                self.unpark(index);
            }
        }
    }

    /// Run `body` on one occupied worker. The owner waits and does not release permits.
    ///
    /// Moved closures and results must be [`Send`]. Owner blocking does not make
    /// thread-affine values transferable.
    pub(in crate::runtime) fn place_once<R: Send>(
        &self,
        workers: WorkerSet,
        body: impl FnOnce() -> R + Send,
    ) -> Result<R, TensorError> {
        let Some(index) = workers.iter().next() else {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "serial CPU placement has no worker",
            ));
        };

        if workers.count() != 1 || !self.rank_runnable(index) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "selected CPU worker retired before serial placement",
            ));
        }

        place_typed(self, index, body)
    }

    fn rank_runnable(&self, index: usize) -> bool {
        let worker = &self.workers[index];
        if !worker.ready.load(Ordering::Acquire) {
            return false;
        }

        match worker.life.load(Ordering::SeqCst) {
            LIFE_LIVE => true,
            LIFE_RETIRING => {
                worker.occupied.load(Ordering::SeqCst) && !worker.retire.load(Ordering::SeqCst)
            }
            _ => false,
        }
    }
}
