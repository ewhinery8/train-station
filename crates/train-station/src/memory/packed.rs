//! Owner-local immutable preparation retention; entries never own source graphs.
use std::collections::VecDeque;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::execution::Value;
use crate::memory::storage::StorageLease;
use crate::operation::{Numerics, TensorSpec};
use crate::runtime::CpuFeatures;

/// NUMA placement knowledge. Unknown is distinct from a group spanning nodes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum NumaLocation {
    #[default]
    /// No placement information is available.
    Unknown,
    /// One identified NUMA node.
    Node(u32),
    /// Placement spans multiple NUMA nodes.
    Mixed,
}

/// Allocation provenance, independent of CPU device identity.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct AllocationPlacement {
    /// Requested locality, without a residency guarantee.
    pub preferred: NumaLocation,
    /// Residency established by observation, or unknown when unobserved.
    pub observed: NumaLocation,
}

impl AllocationPlacement {
    /// Analytical relative access class: observed local0, requested local1,
    /// unknown2, observed remote3. This is not a measured latency estimate.
    #[inline]
    pub(crate) const fn access_cost(self, consumer: NumaLocation) -> u64 {
        match (consumer, self.observed, self.preferred) {
            (NumaLocation::Node(consumer), NumaLocation::Node(resident), _)
                if consumer == resident =>
            {
                0
            }
            (NumaLocation::Node(_), NumaLocation::Node(_), _) => 3,
            (NumaLocation::Node(consumer), NumaLocation::Unknown, NumaLocation::Node(resident))
                if consumer == resident =>
            {
                1
            }
            _ => 2,
        }
    }
}

/// Statistics of the optional packed-operand cache. Idle and borrowed bytes are disjoint;
/// pool-ready bytes are reported separately by [`MemoryStats`](crate::memory::MemoryStats). These
/// are not resident set size.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct PackedCacheStats {
    /// Entries currently retained by the cache.
    pub entries: usize,
    /// Backing charge of all retained entries, idle or borrowed.
    pub cache_bytes: usize,
    /// Retained backing charge with no active reader.
    pub idle_bytes: usize,
    /// Backing charge with active readers, including evicted entries still borrowed.
    pub borrowed_bytes: usize,
    /// Successful exact-identity lookups.
    pub hits: u64,
    /// Lookups without a matching retained entry.
    pub misses: u64,
    /// Initialized packed bytes written, including padding; excludes source reads.
    pub packed_bytes: u64,
    /// Entries removed by invalidation, capacity pressure or cache clearing.
    pub evictions: u64,
    /// Allocation retries after releasing optional retained preparations.
    pub pressure_retries: u64,
}

/// Exact preparation identity; hashes are unnecessary for this bounded small cache.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PackedKey {
    pub source: TensorSpec,
    pub packed: TensorSpec,
    pub format: &'static [u8],
    pub numerics: Numerics,
    pub target: CpuFeatures,
    pub epoch: u64,
    pub placement: AllocationPlacement,
}

#[derive(Default)]
struct Accounts {
    idle: AtomicUsize,
    borrowed: AtomicUsize,
}

const RETAINED: usize = 1 << (usize::BITS - 1);

/// Initialized data-only ownership. No Tensor, Value, GradTrack or runtime.
struct PackedData {
    lease: StorageLease,
    charge: usize,
    state: AtomicUsize,
    accounts: Arc<Accounts>,
}

impl PackedData {
    fn borrow(self: &Arc<Self>) -> PackedBorrow {
        let old = self.state.fetch_add(1, Ordering::Relaxed);
        if old & !RETAINED == 0 {
            self.accounts
                .borrowed
                .fetch_add(self.charge, Ordering::Relaxed);
            if old & RETAINED != 0 {
                self.accounts.idle.fetch_sub(self.charge, Ordering::Relaxed);
            }
        }

        PackedBorrow(Arc::clone(self))
    }

    fn evict(&self) {
        let old = self.state.fetch_and(!RETAINED, Ordering::Relaxed);
        if old == RETAINED {
            self.accounts.idle.fetch_sub(self.charge, Ordering::Relaxed);
        }
    }
}

/// Scoped immutable reader. Clones can leave the owner; eviction cannot revoke them.
#[repr(transparent)]
pub(crate) struct PackedBorrow(Arc<PackedData>);

impl PackedBorrow {
    #[inline]
    pub(crate) fn span(&self) -> (*const u8, usize) {
        (self.0.lease.as_ptr(), self.0.lease.capacity())
    }
}

impl Clone for PackedBorrow {
    fn clone(&self) -> Self {
        self.0.borrow()
    }
}

impl Drop for PackedBorrow {
    fn drop(&mut self) {
        let old = self.0.state.fetch_sub(1, Ordering::Relaxed);
        if old & !RETAINED == 1 {
            self.0
                .accounts
                .borrowed
                .fetch_sub(self.0.charge, Ordering::Relaxed);
            if old & RETAINED != 0 {
                self.0
                    .accounts
                    .idle
                    .fetch_add(self.0.charge, Ordering::Relaxed);
            }
        }
    }
}

struct Entry {
    // Weak bookkeeping keeps the Rc identity allocation from being reused and
    // makes Rc::get_mut fail before host mutation. It keeps no graph alive.
    identity: Weak<Value>,
    key: PackedKey,
    data: Arc<PackedData>,
}

/// Finite FIFO retention in one runtime owner. Evicted data may outlive the cache.
pub(crate) struct PackedCache {
    entries: VecDeque<Entry>,
    limits: (usize, usize),
    bytes: usize,
    accounts: Option<Arc<Accounts>>,
    events: PackedCacheStats,
}

impl PackedCache {
    pub(crate) fn new(limits: (usize, usize)) -> Self {
        Self {
            entries: VecDeque::new(),
            limits,
            bytes: 0,
            accounts: None,
            events: PackedCacheStats::default(),
        }
    }

    #[inline]
    pub(crate) fn empty(&self) -> Self {
        Self::new(self.limits)
    }

    #[inline]
    pub(crate) const fn enabled(&self) -> bool {
        self.limits.0 != 0 && self.limits.1 != 0
    }

    #[inline]
    pub(crate) const fn admits_charge(&self, charge: usize) -> bool {
        self.enabled() && charge <= self.limits.1
    }

    #[inline]
    pub(crate) fn has_retained(&self) -> bool {
        !self.entries.is_empty()
    }

    /// True when `value` has a retained entry for exactly `key`. Unlike [`Self::get`]
    /// it borrows nothing and counts no hit or miss, so a probe cannot change the
    /// statistics or the eviction order of the cache it inspects.
    pub(crate) fn resident(&self, value: &Rc<Value>, key: &PackedKey) -> bool {
        let identity = Rc::downgrade(value);
        self.entries
            .iter()
            .any(|entry| entry.identity.ptr_eq(&identity) && entry.key == *key)
    }

    pub(crate) fn get(&mut self, value: &Rc<Value>, key: &PackedKey) -> Option<PackedBorrow> {
        let identity = Rc::downgrade(value);
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.identity.ptr_eq(&identity) && entry.key == *key);

        if let Some(entry) = entry {
            self.events.hits += 1;
            Some(entry.data.borrow())
        } else {
            self.events.misses += 1;
            None
        }
    }

    /// Called only after complete initialization and successful region execution.
    pub(crate) fn insert(&mut self, value: &Rc<Value>, (key, lease): (PackedKey, StorageLease)) {
        let charge = lease.allocation().charge();
        if !self.admits_charge(charge) {
            return;
        }

        // Metadata is bounded by the same finite entry count; supported keys have
        // rank2 inline layouts. Expired sources are discarded without upgrading.
        self.entries.retain(|entry| {
            if entry.identity.strong_count() != 0 {
                true
            } else {
                self.bytes -= entry.data.charge;
                entry.data.evict();
                self.events.evictions += 1;
                false
            }
        });

        while self.entries.len() >= self.limits.0 || self.bytes > self.limits.1 - charge {
            self.evict_one();
        }

        self.bytes += charge;
        let accounts = self.accounts.get_or_insert_with(Arc::default);
        accounts.idle.fetch_add(charge, Ordering::Relaxed);

        self.entries.push_back(Entry {
            identity: Rc::downgrade(value),
            key,
            data: Arc::new(PackedData {
                lease,
                charge,
                state: AtomicUsize::new(RETAINED),
                accounts: Arc::clone(accounts),
            }),
        });
    }

    /// Mutation can preserve a unique Value allocation only after every cache
    /// identity for it is removed. Independent packed readers keep old data.
    pub(crate) fn invalidate(&mut self, value: &Rc<Value>) {
        let identity = Rc::downgrade(value);
        self.entries.retain(|entry| {
            if !entry.identity.ptr_eq(&identity) {
                return true;
            }
            self.bytes -= entry.data.charge;
            self.events.evictions += 1;
            entry.data.evict();
            false
        });
    }

    fn evict_one(&mut self) {
        if let Some(entry) = self.entries.pop_front() {
            self.bytes -= entry.data.charge;
            self.events.evictions += 1;
            entry.data.evict();
        }
    }

    pub(crate) fn clear(&mut self) {
        while !self.entries.is_empty() {
            self.evict_one();
        }
    }

    #[inline]
    pub(crate) fn note_pack(&mut self, bytes: usize) {
        self.events.packed_bytes += bytes as u64;
    }

    #[inline]
    pub(crate) fn note_retry(&mut self) {
        self.events.pressure_retries += 1;
    }

    pub(crate) fn stats(&self) -> PackedCacheStats {
        PackedCacheStats {
            entries: self.entries.len(),
            cache_bytes: self.bytes,
            idle_bytes: self
                .accounts
                .as_ref()
                .map_or(0, |accounts| accounts.idle.load(Ordering::Relaxed)),
            borrowed_bytes: self
                .accounts
                .as_ref()
                .map_or(0, |accounts| accounts.borrowed.load(Ordering::Relaxed)),
            ..self.events
        }
    }
}

impl Drop for PackedCache {
    fn drop(&mut self) {
        self.clear();
    }
}
