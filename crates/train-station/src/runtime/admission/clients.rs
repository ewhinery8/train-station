//! Unbounded client slab, CPU masks, and outstanding-work limits.

use std::cell::UnsafeCell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
#[cfg(test)]
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::caller_share::release_client_shares;
use crate::runtime::admission::cpu_set::CpuSetLease;
use crate::runtime::admission::lease::{
    claim_executor_key, claim_generation, lease_count, lease_generation, lease_word, undo_lease,
};
use crate::runtime::admission::{Admission, ClientId};
use crate::runtime::hardware::{
    AffinityPolicy, CpuExecutionOptions, CpuPreparation, CpuThreading, HardwareProfile,
    PinningSupport,
};

pub(in crate::runtime) const CLIENT_CHUNK: usize = 32;
pub(in crate::runtime) const OWNERS_NONE: usize = 0;
pub(in crate::runtime) const OWNERS_LIVE: usize = 1;
pub(in crate::runtime) const OWNERS_CLAIM: usize = 2;

static NEXT_EXECUTOR_KEY: AtomicUsize = AtomicUsize::new(1);

#[cfg(test)]
pub(in crate::runtime) static RETAIN_GATE: AtomicU8 = AtomicU8::new(0);
#[cfg(test)]
pub(in crate::runtime) static RELEASE_GATE: AtomicU8 = AtomicU8::new(0);

pub(in crate::runtime) struct ClientBind<'a> {
    pub options: &'a CpuExecutionOptions,
    pub profile: &'a HardwareProfile,
    pub cap: usize,
}

pub(in crate::runtime) struct ClientChunk {
    pub(in crate::runtime) slots: [ClientSlot; CLIENT_CHUNK],
    pub(in crate::runtime) next: AtomicPtr<ClientChunk>,
}

pub(in crate::runtime) struct ClientSlot {
    pub(in crate::runtime) owners: AtomicUsize,
    pub(in crate::runtime) leases: AtomicU64,
    pub(in crate::runtime) generation: AtomicU64,
    pub(in crate::runtime) max_outstanding: AtomicUsize,
    pub(in crate::runtime) max_workers: AtomicUsize,
    pub(in crate::runtime) cpu_restricted: AtomicBool,
    pub(super) cpu_ids: UnsafeCell<Option<Box<[u32]>>>,
    pub(in crate::runtime) affinity: AtomicU8,
    pub(in crate::runtime) threading: AtomicU8,
    pub(in crate::runtime) preparation: AtomicU8,
    /// Counts changes of `preparation` so plans compiled under an old setting retire.
    pub(in crate::runtime) preparation_epoch: AtomicU64,
}

// SAFETY: owner claim publishes fields before OWNERS_LIVE. CPU IDs are replaced only
// after claiming a generation with zero leases; every reader retains that generation.
unsafe impl Sync for ClientSlot {}

impl ClientSlot {
    pub(in crate::runtime) const fn new() -> Self {
        Self {
            owners: AtomicUsize::new(OWNERS_NONE),
            leases: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            max_outstanding: AtomicUsize::new(1),
            max_workers: AtomicUsize::new(0),
            cpu_restricted: AtomicBool::new(false),
            cpu_ids: UnsafeCell::new(None),
            affinity: AtomicU8::new(0),
            threading: AtomicU8::new(CpuThreading::HelpersAllowed as u8),
            preparation: AtomicU8::new(CpuPreparation::Allowed as u8),
            preparation_epoch: AtomicU64::new(0),
        }
    }

    /// Invocations this client may have outstanding at once, at least one.
    #[inline]
    pub(in crate::runtime) fn outstanding(&self) -> usize {
        self.max_outstanding.load(Ordering::Acquire).max(1)
    }

    /// Workers one invocation may use: zero while unbound, one without helper threads.
    #[inline]
    pub(in crate::runtime) fn workers(&self) -> usize {
        match self.max_workers.load(Ordering::Acquire) {
            0 => 0,
            ceiling if self.permits_helpers() => ceiling,
            _ => 1,
        }
    }

    /// Whether invocations of this client may publish work to helper threads.
    #[inline]
    pub(in crate::runtime) fn permits_helpers(&self) -> bool {
        cfg!(feature = "parallel")
            && self.threading.load(Ordering::Acquire) != CpuThreading::CallerOnly as u8
    }

    /// Whether this client's work is confined to its CPU mask.
    #[inline]
    pub(in crate::runtime) fn restricted(&self) -> bool {
        self.cpu_restricted.load(Ordering::Acquire)
    }

    /// The client's worker pinning policy.
    #[inline]
    pub(in crate::runtime) fn affinity(&self) -> AffinityPolicy {
        match self.affinity.load(Ordering::Acquire) {
            1 => AffinityPolicy::Required,
            2 => AffinityPolicy::Unpinned,
            _ => AffinityPolicy::Automatic,
        }
    }
}

impl ClientChunk {
    pub(in crate::runtime) fn new() -> Self {
        Self {
            slots: [const { ClientSlot::new() }; CLIENT_CHUNK],
            next: AtomicPtr::new(ptr::null_mut()),
        }
    }
}

impl Admission {
    pub(in crate::runtime) fn bind(&self) -> Result<(), TensorError> {
        // Client IDs are Copy and can outlive every executor allocation.
        let executor = claim_executor_key(&NEXT_EXECUTOR_KEY)
            .ok_or_else(|| TensorError::catalog("CPU executor instance identities exhausted"))?;
        self.executor.store(executor, Ordering::Release);
        Ok(())
    }

    pub(in crate::runtime) fn install_home(&self, options: &CpuExecutionOptions, cap: usize) {
        let workers = options.max_workers().unwrap_or(cap as u32) as usize;
        self.head.slots[0]
            .max_workers
            .store(workers.max(1).min(cap.max(1)), Ordering::Release);
        self.head.slots[0]
            .affinity
            .store(options.affinity() as u8, Ordering::Release);
        self.head.slots[0]
            .threading
            .store(options.threading() as u8, Ordering::Release);
        self.head.slots[0]
            .preparation
            .store(options.preparation() as u8, Ordering::Release);
        self.store_cpu(&self.head.slots[0], options.allowed_cpus());
    }

    pub(in crate::runtime) fn refresh_home_mask(
        &self,
        _state: &crate::runtime::executor::state::ExecutorState,
    ) {
        self.head.slots[0].max_outstanding.store(
            invocation_limit(self.head.slots[0].max_workers.load(Ordering::Acquire)),
            Ordering::Release,
        );
    }

    pub(in crate::runtime) fn register(
        &self,
        bind: ClientBind<'_>,
    ) -> Result<ClientId, TensorError> {
        let workers = client_workers(bind.options, bind.profile, bind.cap)?;

        let mut chunk = self.head.as_ref();
        let mut base = 0u32;
        loop {
            let start = if base == 0 { 1 } else { 0 };
            for index in start..CLIENT_CHUNK {
                let slot = &chunk.slots[index];

                if slot
                    .owners
                    .compare_exchange(
                        OWNERS_NONE,
                        OWNERS_CLAIM,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                    .is_err()
                {
                    continue;
                }

                let Some(generation) = claim_generation(slot) else {
                    slot.owners.store(OWNERS_NONE, Ordering::SeqCst);
                    continue;
                };

                slot.max_workers.store(workers, Ordering::Release);
                slot.max_outstanding
                    .store(invocation_limit(bind.cap), Ordering::Release);
                slot.affinity
                    .store(bind.options.affinity() as u8, Ordering::Release);
                slot.threading
                    .store(bind.options.threading() as u8, Ordering::Release);
                slot.preparation
                    .store(bind.options.preparation() as u8, Ordering::Release);
                self.store_cpu(slot, bind.options.allowed_cpus());
                slot.generation.store(generation, Ordering::SeqCst);
                slot.owners.store(OWNERS_LIVE, Ordering::SeqCst);

                return Ok(ClientId::from_parts(
                    self.executor.load(Ordering::Acquire),
                    base + index as u32,
                    generation,
                ));
            }

            chunk = self.next_chunk(chunk)?;
            base += CLIENT_CHUNK as u32;
        }
    }

    fn next_chunk(&self, chunk: &ClientChunk) -> Result<&ClientChunk, TensorError> {
        let next = chunk.next.load(Ordering::Acquire);

        if !next.is_null() {
            // SAFETY: chunks are appended and live until Admission drop.
            return Ok(unsafe { &*next });
        }

        let fresh = Box::into_raw(Box::new(ClientChunk::new()));
        match chunk.next.compare_exchange(
            ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                // SAFETY: this thread published `fresh` as the next chunk.
                Ok(unsafe { &*fresh })
            }
            Err(winner) => {
                // SAFETY: this thread uniquely owns the unpublished chunk.
                drop(unsafe { Box::from_raw(fresh) });
                // SAFETY: winner is the live published chunk.
                Ok(unsafe { &*winner })
            }
        }
    }

    pub(crate) fn try_retain(&self, client: ClientId) -> bool {
        if !self.same_executor(client) {
            return false;
        }

        let Some(slot) = self.slot_at(client.index()) else {
            return false;
        };

        loop {
            if slot.owners.load(Ordering::SeqCst) != OWNERS_LIVE {
                return false;
            }

            let word = slot.leases.load(Ordering::SeqCst);
            if lease_generation(word) != client.generation() {
                return false;
            }

            #[cfg(test)]
            retain_gate();
            let word = slot.leases.load(Ordering::SeqCst);
            let generation = lease_generation(word);
            let count = lease_count(word);

            if slot.owners.load(Ordering::SeqCst) != OWNERS_LIVE
                || generation != client.generation()
            {
                return false;
            }

            if count == u32::MAX {
                return false;
            }

            let next = lease_word(generation, count + 1);
            if slot
                .leases
                .compare_exchange(word, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                if slot.owners.load(Ordering::SeqCst) == OWNERS_LIVE
                    && lease_generation(slot.leases.load(Ordering::SeqCst)) == generation
                {
                    return true;
                }

                undo_lease(slot, generation);
                return false;
            }
        }
    }

    pub(crate) fn release_owner(&self, client: ClientId) -> bool {
        // Pin the generation before changing the separate owner word. Without
        // this lease a stale releaser can clear a newly registered owner's bit;
        // a post-CAS generation check cannot undo concurrent reuse safely.
        if !self.try_retain(client) {
            return false;
        }

        let slot = self.slot_at(client.index()).expect("retained client slot");

        #[cfg(test)]
        if RELEASE_GATE
            .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            while RELEASE_GATE.load(Ordering::Acquire) == 2 {
                thread::yield_now();
            }
        }

        let released = slot
            .owners
            .compare_exchange(OWNERS_LIVE, OWNERS_NONE, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();

        undo_lease(slot, client.generation());
        if released {
            release_client_shares(client);
        }

        released
    }

    pub(crate) fn release_lease(&self, client: ClientId) {
        if !self.same_executor(client) {
            return;
        }

        let Some(slot) = self.slot_at(client.index()) else {
            return;
        };

        undo_lease(slot, client.generation());
    }

    pub(in crate::runtime) fn client_workers(&self, client: ClientId) -> usize {
        self.slot(client).map_or(0, ClientSlot::workers)
    }

    #[cfg(test)]
    pub(in crate::runtime) fn client_permits_helpers(&self, client: ClientId) -> bool {
        self.slot(client).is_some_and(ClientSlot::permits_helpers)
    }

    /// False for a stale client; preparation is an optional capability.
    pub(in crate::runtime) fn client_prepares(&self, client: ClientId) -> bool {
        self.slot(client).is_some_and(|slot| {
            slot.preparation.load(Ordering::Acquire) == CpuPreparation::Allowed as u8
        })
    }

    pub(in crate::runtime) fn cpu_restricted(&self, client: ClientId) -> bool {
        self.slot(client).is_none_or(ClientSlot::restricted)
    }

    pub(in crate::runtime) fn cpu_mask(&self, client: ClientId) -> CpuSetLease<'_> {
        CpuSetLease::new(self, client)
    }

    pub(in crate::runtime) fn client_affinity(&self, client: ClientId) -> AffinityPolicy {
        self.slot(client)
            .map_or(AffinityPolicy::Automatic, ClientSlot::affinity)
    }

    /// The live slot of `client`. Callers that need several of its facts resolve it
    /// once and read them from the slot.
    #[inline]
    pub(in crate::runtime) fn slot(&self, client: ClientId) -> Option<&ClientSlot> {
        if !self.same_executor(client) {
            return None;
        }

        let slot = self.slot_at(client.index())?;
        if lease_generation(slot.leases.load(Ordering::SeqCst)) != client.generation() {
            return None;
        }

        (slot.owners.load(Ordering::SeqCst) == OWNERS_LIVE).then_some(slot)
    }

    fn same_executor(&self, client: ClientId) -> bool {
        let mine = self.executor.load(Ordering::Acquire);
        client.executor_key() == 0 || mine == 0 || client.executor_key() == mine
    }

    pub(in crate::runtime) fn slot_at(&self, index: u32) -> Option<&ClientSlot> {
        let mut chunk = self.head.as_ref();
        let mut remain = index as usize;
        loop {
            if remain < CLIENT_CHUNK {
                return Some(&chunk.slots[remain]);
            }

            remain -= CLIENT_CHUNK;
            let next = chunk.next.load(Ordering::Acquire);
            if next.is_null() {
                return None;
            }

            // SAFETY: chunks live until Admission drop.
            chunk = unsafe { &*next };
        }
    }

    fn store_cpu(&self, slot: &ClientSlot, allowed: Option<&[u32]>) {
        // SAFETY: registration owns the claimed slot with no outstanding leases;
        // the home slot is initialized before the executor is published.
        unsafe { *slot.cpu_ids.get() = allowed.map(Box::from) };
        slot.cpu_restricted
            .store(allowed.is_some(), Ordering::Release);
    }
}

#[cfg(test)]
impl Admission {
    pub(in crate::runtime) fn force_idle_generation(&self, client: ClientId, generation: u64) {
        let slot = self.slot_at(client.index()).expect("client slot");

        assert_eq!(slot.owners.load(Ordering::SeqCst), OWNERS_NONE);
        assert_eq!(lease_count(slot.leases.load(Ordering::SeqCst)), 0);

        let generation = generation & 0xffff_ffff;
        slot.leases
            .store(lease_word(generation, 0), Ordering::SeqCst);
        slot.generation.store(generation, Ordering::SeqCst);
    }
}

#[cfg(test)]
fn retain_gate() {
    if RETAIN_GATE
        .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        while RETAIN_GATE.load(Ordering::Acquire) == 2 {
            thread::yield_now();
        }
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        let mut next = self.head.next.load(Ordering::Acquire);
        while !next.is_null() {
            // SAFETY: unique owner; waiters are gone.
            let chunk = unsafe { Box::from_raw(next) };
            next = chunk.next.load(Ordering::Acquire);
        }
    }
}

pub(in crate::runtime) fn client_workers(
    options: &CpuExecutionOptions,
    profile: &HardwareProfile,
    cap: usize,
) -> Result<usize, TensorError> {
    if options.affinity() == AffinityPolicy::Required
        && profile.pinning() != PinningSupport::HardAffinity
    {
        return Err(TensorError::new(
            ErrorKind::Catalog,
            "required CPU pinning is unavailable on this platform",
        ));
    }

    let mut workers = options
        .max_workers()
        .unwrap_or(profile.preferred_workers(options.placement())) as usize;
    if let Some(cpus) = options.allowed_cpus() {
        workers = workers.min(profile.restrict(cpus)?.logical_processor_count() as usize);
    }

    Ok(workers.max(1).min(cap.max(1)))
}

pub(in crate::runtime) fn invocation_limit(cap: usize) -> usize {
    cap.max(1).saturating_mul(2)
}
