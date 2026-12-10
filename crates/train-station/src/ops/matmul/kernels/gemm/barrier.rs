//! Team barrier for one packed-B panel. Lock-free: a short spin, then park/unpark.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{self, Thread};

const SLOTS: usize = crate::kernel::MATMUL_TEAM_LIMIT as usize;

/// Polls of the generation before a waiter parks. A poll with its pause hint takes tens of
/// nanoseconds, so this bounds the spin near the cost of one park and wake.
const SPINS: u32 = 2048;

struct Slot {
    thread: UnsafeCell<Option<Thread>>,
}

/// Sense-reversing barrier for the workers of one GEMM team.
pub(in crate::ops::matmul) struct TeamBarrier {
    workers: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
    slots: [Slot; SLOTS],
}

impl TeamBarrier {
    /// Widest team one barrier holds.
    pub(in crate::ops::matmul) const CAPACITY: usize = SLOTS;

    pub(in crate::ops::matmul) fn new(workers: usize) -> Self {
        Self {
            workers,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            slots: std::array::from_fn(|_| Slot {
                thread: UnsafeCell::new(None),
            }),
        }
    }

    /// Wait until every worker reaches this call.
    ///
    /// Each rank publishes its `Thread` before `arrived.fetch_add(AcqRel)`.
    /// The last arriver copies those handles, publishes the next generation,
    /// then unparks. A waiter parks only while the generation is unchanged, so
    /// an unpark that arrives first is kept by `Thread` and `park` returns.
    pub(in crate::ops::matmul) fn wait(&self, rank: usize) {
        if self.workers <= 1 {
            return;
        }

        debug_assert!(rank < self.workers && self.workers <= SLOTS);
        let generation = self.generation.load(Ordering::Acquire);

        // SAFETY: this rank exclusively writes its slot until the leader copies it.
        unsafe {
            *self.slots[rank].thread.get() = Some(thread::current());
        }

        let here = self.arrived.fetch_add(1, Ordering::AcqRel) + 1;
        if here == self.workers {
            self.release(generation);
            return;
        }

        // The phases between barriers are balanced, so the rest of the team is usually a
        // few microseconds behind: far less than a park and its wake cost.
        for _ in 0..SPINS {
            if self.generation.load(Ordering::Acquire) != generation {
                return;
            }
            std::hint::spin_loop();
        }

        while self.generation.load(Ordering::Acquire) == generation {
            thread::park();
        }
    }

    fn release(&self, generation: usize) {
        let mut threads: [Option<Thread>; SLOTS] = std::array::from_fn(|_| None);

        for (rank, slot) in threads.iter_mut().enumerate().take(self.workers) {
            // SAFETY: `arrived` reached `workers`, so each slot store happens-before
            // this acquire RMW. The copy happens before the next generation is published,
            // so the next `wait` cannot overwrite the slot yet.
            *slot = unsafe { (*self.slots[rank].thread.get()).take() };
        }

        self.arrived.store(0, Ordering::Release);
        self.generation
            .store(generation.wrapping_add(1), Ordering::Release);

        for thread in threads.into_iter().flatten() {
            thread.unpark();
        }
    }
}

// SAFETY: slot `rank` is written only by that rank before the release RMW, and
// read only by the leader after that RMW. The team shares one barrier.
unsafe impl Sync for TeamBarrier {}
