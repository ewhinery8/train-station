//! Waiter table and process admission budget.

pub(super) mod budget;
pub(super) mod caller_share;
pub(super) mod clients;
mod cpu_set;
pub(super) mod lease;
pub(super) mod worker_set;

use std::cell::{Cell, UnsafeCell};
use std::hash::Hash;
#[cfg(test)]
use std::hint;
use std::ptr;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::thread::{self, Thread};

use caller_share::idle_slot_count;
use clients::{ClientChunk, OWNERS_LIVE, invocation_limit};

pub(super) const WORKER_CAP_UNINIT: usize = 0;
const WAIT_CAP: usize = 32;
const WAIT_EMPTY: u8 = 0;
const WAIT_CLAIMED: u8 = 1;
const WAIT_PUBLISHED: u8 = 2;
const WAIT_RETIRING: u8 = 3;
const KIND_BUDGET: u8 = 0;
pub(super) const ADMISSIONS: usize = 256;
pub(super) static ADMISSION_CAP: AtomicUsize = AtomicUsize::new(WORKER_CAP_UNINIT);
pub(super) static ADMISSION_RESERVED: AtomicUsize = AtomicUsize::new(0);
pub(super) static ADMISSION_ACTIVE: AtomicUsize = AtomicUsize::new(0);
pub(super) static ADMISSION_CALLERS: AtomicUsize = AtomicUsize::new(0);
pub use budget::{AdmissionPriority, AdmissionRequest, ClientId};
pub(super) use clients::ClientBind;

pub(super) struct Admission {
    waiters: Box<[Waiter]>,
    pub(super) head: Box<ClientChunk>,
    ticket: AtomicU64,
    reserved_ticket: AtomicU64,
    reserved_need: AtomicUsize,
    waiters_live: AtomicUsize,
    table_stack: AtomicPtr<TableNode>,
    pub(super) executor: AtomicUsize,
}

struct TableNode {
    thread: Thread,
    next: AtomicPtr<TableNode>,
}

struct Waiter {
    state: AtomicU8,
    unplaced: AtomicBool,
    readers: AtomicUsize,
    ticket: AtomicU64,
    requested: AtomicUsize,
    client_slot: AtomicU32,
    client_gen: AtomicU64,
    priority: AtomicU8,
    kind: AtomicU8,
    parked: UnsafeCell<Option<Thread>>,
}

pub(super) static ADMISSION_READERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static PUBLISHED_WAITERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static ADMISSION_TABLE: [AtomicPtr<Admission>; ADMISSIONS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; ADMISSIONS];
#[cfg(test)]
pub(super) static TABLE_GATE: AtomicU8 = AtomicU8::new(0);
#[cfg(test)]
pub(super) static TABLE_PARKS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Row this thread published and has not dequeued. A waiter rechecks after
    /// its own releases, so its wakes skip this row instead of self-unparking.
    static WAITING: Cell<*const Waiter> = const { Cell::new(ptr::null()) };
}

fn is_self(waiter: &Waiter) -> bool {
    ptr::eq(WAITING.get(), waiter)
}

// SAFETY: waiter thread cells are written under CLAIMED and read under PUBLISHED+readers.
unsafe impl Sync for Waiter {}
// SAFETY: the table stack publishes heap nodes; waiters do not read a node after the push.
unsafe impl Sync for Admission {}

impl Admission {
    pub(super) fn new(local_cap: usize) -> Self {
        let waiters = (0..WAIT_CAP).map(|_| Waiter::new()).collect();
        let admission = Self {
            waiters,
            head: Box::new(ClientChunk::new()),
            ticket: AtomicU64::new(1),
            reserved_ticket: AtomicU64::new(0),
            reserved_need: AtomicUsize::new(0),
            waiters_live: AtomicUsize::new(0),
            table_stack: AtomicPtr::new(ptr::null_mut()),
            executor: AtomicUsize::new(0),
        };

        let home = &admission.head.slots[0];
        home.owners.store(OWNERS_LIVE, Ordering::Release);
        home.max_workers.store(local_cap.max(1), Ordering::Release);
        home.max_outstanding
            .store(invocation_limit(local_cap), Ordering::Release);

        admission
    }

    pub(super) fn production_waiting(&self) -> bool {
        self.waiters.iter().any(|waiter| {
            waiter.state.load(Ordering::Acquire) == WAIT_PUBLISHED
                && waiter.priority.load(Ordering::Acquire) == AdmissionPriority::Production as u8
        })
    }

    pub(super) fn has_waiters(&self) -> bool {
        self.waiters_live.load(Ordering::Acquire) > 0
    }

    pub(super) fn waiter_ticket(&self, index: usize) -> u64 {
        self.waiters[index].ticket.load(Ordering::Acquire)
    }

    pub(super) fn reserved_need(&self) -> usize {
        self.reserved_need.load(Ordering::Acquire)
    }

    pub(super) fn reserve(&self, ticket: u64, need: usize) {
        self.reserved_ticket.store(ticket, Ordering::Release);
        self.reserved_need.store(need, Ordering::Release);
    }

    /// Budget wakes skip a placement-blocked row; units and idle shares cannot
    /// place it, and two such waiters would otherwise wake each other forever.
    /// `wake_placement` ignores the flag. The owner clears it (SeqCst) before
    /// each pass's SeqCst checks, so a waker that still reads `true` read it
    /// before the clear and its earlier release is visible to that pass.
    pub(super) fn clear_unplaced(&self, index: usize) {
        self.waiters[index].unplaced.store(false, Ordering::SeqCst);
    }

    pub(super) fn mark_unplaced(&self, index: usize) {
        self.waiters[index].unplaced.store(true, Ordering::SeqCst);
    }

    pub(super) fn clear_reserve(&self, ticket: u64) {
        if self.reserved_ticket.load(Ordering::Acquire) == ticket {
            self.reserved_ticket.store(0, Ordering::Release);
            self.reserved_need.store(0, Ordering::Release);
        }
    }

    pub(super) fn enqueue(&self, request: AdmissionRequest) -> usize {
        self.enqueue_kind(request, KIND_BUDGET)
    }

    pub(super) fn enqueue_kind(&self, request: AdmissionRequest, kind: u8) -> usize {
        loop {
            for (index, waiter) in self.waiters.iter().enumerate() {
                if waiter
                    .state
                    .compare_exchange(
                        WAIT_EMPTY,
                        WAIT_CLAIMED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    waiter.ticket.store(
                        self.ticket.fetch_add(1, Ordering::AcqRel),
                        Ordering::Release,
                    );
                    waiter
                        .requested
                        .store(request.requested.max(1), Ordering::Release);
                    waiter
                        .client_slot
                        .store(request.client.index(), Ordering::Release);
                    waiter
                        .client_gen
                        .store(request.client.generation(), Ordering::Release);
                    waiter
                        .priority
                        .store(request.priority as u8, Ordering::Release);
                    waiter.kind.store(kind, Ordering::Release);

                    // SAFETY: CLAIMED is exclusive; readers require PUBLISHED.
                    unsafe { *waiter.parked.get() = Some(thread::current()) };
                    waiter.state.store(WAIT_PUBLISHED, Ordering::Release);
                    self.waiters_live.fetch_add(1, Ordering::AcqRel);
                    PUBLISHED_WAITERS.fetch_add(1, Ordering::SeqCst);
                    WAITING.set(ptr::from_ref(waiter));

                    return index;
                }
            }
            self.park_for_table_slot();
        }
    }

    pub(super) fn dequeue(&self, index: usize) {
        let waiter = &self.waiters[index];
        WAITING.set(ptr::null());

        if waiter
            .state
            .compare_exchange(
                WAIT_PUBLISHED,
                WAIT_RETIRING,
                Ordering::SeqCst,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }

        // Reader entry and the published-state check must be ordered against
        // retirement before an UnsafeCell payload may be reclaimed.
        while waiter.readers.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }

        // SAFETY: RETIRING with readers==0; this thread exclusively owns the cell.
        unsafe { *waiter.parked.get() = None };

        // SeqCst store then `wake_table_slot`'s SeqCst stack swap; see `park_for_table_slot`.
        waiter.state.store(WAIT_EMPTY, Ordering::SeqCst);
        self.waiters_live.fetch_sub(1, Ordering::AcqRel);
        PUBLISHED_WAITERS.fetch_sub(1, Ordering::AcqRel);

        self.wake_table_slot();
        self.wake_budget();
    }

    /// Sleeps until a later `unpark`. Callers publish, recheck free units and
    /// idle slots, and only then park. An `unpark` that arrives first is kept.
    pub(super) fn park(&self) {
        thread::park();
    }

    /// Unparks budget waiters that freed capacity or an idle share can satisfy.
    pub(super) fn wake_budget(&self) {
        if self.waiters_live.load(Ordering::Acquire) == 0 {
            return;
        }

        let mut room = free_budget_units().saturating_add(idle_slot_count());
        if room == 0 {
            return;
        }

        let mut rows = [(u8::MAX, u64::MAX, 0usize); WAIT_CAP];
        let mut count = 0usize;

        for (index, waiter) in self.waiters.iter().enumerate() {
            if waiter.state.load(Ordering::Acquire) != WAIT_PUBLISHED
                || waiter.kind.load(Ordering::Acquire) != KIND_BUDGET
                || waiter.unplaced.load(Ordering::SeqCst)
                || is_self(waiter)
            {
                continue;
            }

            rows[count] = (
                waiter.priority.load(Ordering::Acquire),
                waiter.ticket.load(Ordering::Acquire),
                index,
            );
            count += 1;
        }

        rows[..count].sort_unstable();
        let production = rows[..count]
            .iter()
            .any(|row| row.0 == AdmissionPriority::Production as u8);

        for row in &rows[..count] {
            if room == 0 {
                break;
            }

            if production && row.0 != AdmissionPriority::Production as u8 {
                continue;
            }

            self.unpark_waiter(row.2);
            room -= 1;
        }
    }

    /// Placement changed (worker freed, rebind done, capacity grew). Any other
    /// published waiter may now fit. The changer's SeqCst store precedes the
    /// SeqCst gate load; a waiter publishes (SeqCst count) before its SeqCst
    /// occupy CAS, so either the gate sees the waiter or the CAS sees the change.
    pub(super) fn wake_placement(&self) {
        if published_waiters() == 0 {
            return;
        }

        for (index, waiter) in self.waiters.iter().enumerate() {
            if waiter.state.load(Ordering::Acquire) == WAIT_PUBLISHED
                && waiter.kind.load(Ordering::Acquire) == KIND_BUDGET
                && !is_self(waiter)
            {
                self.unpark_waiter(index);
            }
        }
    }

    fn unpark_waiter(&self, index: usize) {
        let waiter = &self.waiters[index];
        if waiter.state.load(Ordering::Acquire) != WAIT_PUBLISHED {
            return;
        }

        waiter.readers.fetch_add(1, Ordering::SeqCst);
        if waiter.state.load(Ordering::SeqCst) != WAIT_PUBLISHED {
            waiter.readers.fetch_sub(1, Ordering::SeqCst);
            return;
        }

        // SAFETY: PUBLISHED payload is live until RETIRING waits for readers.
        let owner = unsafe { (*waiter.parked.get()).clone() };
        waiter.readers.fetch_sub(1, Ordering::SeqCst);

        if let Some(owner) = owner {
            owner.unpark();
        }
    }

    fn park_for_table_slot(&self) {
        // Armed before the node is published. A dequeue that drains every row
        // during the hold does not see this waiter; the recheck below must.
        #[cfg(test)]
        if TABLE_GATE
            .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            while TABLE_GATE.load(Ordering::Acquire) == 2 {
                hint::spin_loop();
            }
        }

        let node = Box::new(TableNode {
            thread: thread::current(),
            next: AtomicPtr::new(ptr::null_mut()),
        });
        let raw = Box::into_raw(node);

        loop {
            let head = self.table_stack.load(Ordering::SeqCst);
            // SAFETY: `raw` is unpublished until the CAS below, so this write is exclusive.
            unsafe { (*raw).next.store(head, Ordering::Relaxed) };
            if self
                .table_stack
                .compare_exchange(head, raw, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                break;
            }
        }

        // `dequeue` stores a row EMPTY, then swaps this stack. The push CAS
        // happens-before this load. Either the load sees EMPTY, or the swap
        // sees this node and unparks. `park` keeps an earlier unpark.
        if self
            .waiters
            .iter()
            .any(|waiter| waiter.state.load(Ordering::SeqCst) == WAIT_EMPTY)
        {
            return;
        }

        #[cfg(test)]
        TABLE_PARKS.fetch_add(1, Ordering::Relaxed);
        thread::park();
    }

    fn wake_table_slot(&self) {
        let mut head = self.table_stack.swap(ptr::null_mut(), Ordering::SeqCst);
        while !head.is_null() {
            // SAFETY: the swap took the published list. The waiter does not read the node after the
            // push.
            let node = unsafe { Box::from_raw(head) };
            head = node.next.load(Ordering::Acquire);
            node.thread.unpark();
        }
    }

    pub(super) fn oldest_ticket(&self) -> u64 {
        let mut oldest = u64::MAX;

        for waiter in self.waiters.iter() {
            if waiter.state.load(Ordering::Acquire) != WAIT_PUBLISHED {
                continue;
            }
            if waiter.priority.load(Ordering::Acquire) != AdmissionPriority::Production as u8 {
                continue;
            }

            oldest = oldest.min(waiter.ticket.load(Ordering::Acquire));
        }

        oldest
    }
}

impl Waiter {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(WAIT_EMPTY),
            unplaced: AtomicBool::new(false),
            readers: AtomicUsize::new(0),
            ticket: AtomicU64::new(0),
            requested: AtomicUsize::new(0),
            client_slot: AtomicU32::new(0),
            client_gen: AtomicU64::new(0),
            priority: AtomicU8::new(0),
            kind: AtomicU8::new(KIND_BUDGET),
            parked: UnsafeCell::new(None),
        }
    }
}

pub(crate) use budget::in_cpu_worker;
pub(super) use budget::{
    current_worker, free_budget_units, init_process_cap, publish_process_cap, published_waiters,
    register_admission, release_active, release_persistent, reserve_exclusive, reserve_persistent,
    try_active, try_admit_callers, uncount_callers, unregister_admission, wake_budget_after,
};
#[cfg(feature = "parallel")]
pub(super) use budget::{mark_cpu_worker, mark_cpu_worker_slot};
#[cfg(test)]
pub(crate) use budget::{note_process_rmw, process_wide_rmw_count, reset_process_wide_rmw_count};

const fn assert_copy_hash<T: Copy + Eq + Hash + core::fmt::Debug>() {}
const _: () = assert_copy_hash::<ClientId>();
const _: () = assert_copy_hash::<AdmissionPriority>();
const _: () = assert_copy_hash::<AdmissionRequest>();
