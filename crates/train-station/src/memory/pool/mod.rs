//! Bounded reuse of host and device backing with coherent policy admission.
mod device_pool;
pub use device_pool::DeviceFrame;
mod scoped;
mod siding;
pub(in crate::memory) use scoped::ScopedAllocation;
use std::array;
use std::cell::Cell;
use std::sync::Arc;
#[cfg(test)]
use std::sync::OnceLock;
#[cfg(feature = "validation")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::memory::packed::NumaLocation;
use crate::memory::policy::{MemoryPolicy, MemoryStats, PoolAccounts, PoolDiagnostics};
use crate::memory::storage::Allocation;
use crate::memory::vm::{HostAllocator, HostAllocatorKind};
use crate::runtime::{DeviceInstance, MemoryDomain, MemoryKind};
use siding::{Bowl, CLASS_COUNT};

/// Byte count, alignment, device identity and memory kind for a pool checkout.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AllocationRequest {
    pub(crate) bytes: usize,
    pub(crate) alignment: usize,
    pub(crate) device: DeviceInstance,
    pub(crate) kind: MemoryKind,
}

impl AllocationRequest {
    /// Uses the device's ordinary memory kind; pinned or managed requests override it.
    #[inline]
    pub const fn new(bytes: usize, alignment: usize, device: DeviceInstance) -> Self {
        Self {
            bytes,
            alignment,
            device,
            kind: MemoryKind::for_device(device),
        }
    }

    #[inline]
    /// Logical checkout size in bytes, before pool rounding.
    pub const fn bytes(self) -> usize {
        self.bytes
    }

    #[inline]
    /// Replaces the logical checkout size in bytes.
    pub const fn with_bytes(mut self, bytes: usize) -> Self {
        self.bytes = bytes;
        self
    }

    #[inline]
    /// Requested payload-address alignment in bytes.
    pub const fn alignment(self) -> usize {
        self.alignment
    }

    #[inline]
    /// Replaces the requested payload-address alignment.
    pub const fn with_alignment(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }

    #[inline]
    /// Device that will own the backing.
    pub const fn device(self) -> DeviceInstance {
        self.device
    }

    #[inline]
    /// Replaces the device while retaining the currently selected memory kind.
    pub const fn with_device(mut self, device: DeviceInstance) -> Self {
        self.device = device;
        self
    }

    #[inline]
    /// Host, device, pinned or managed backing requested for this checkout.
    pub const fn kind(self) -> MemoryKind {
        self.kind
    }

    #[inline]
    /// Overrides the device's ordinary backing kind.
    pub const fn with_kind(mut self, kind: MemoryKind) -> Self {
        self.kind = kind;
        self
    }
}

/// Shared reuse cache for host and device backing.
///
/// Ready retention and backing follow [`MemoryPolicy`]. The default is
/// [`MemoryPolicy::DEFAULT`]: unbounded backing and a 64 MiB cache.
///
/// Event counters from [`PoolDiagnostics`] have the same meaning for host and
/// device backing. Read snapshots after quiescence to reconcile transitions:
///
/// - `hits` and `takes` count usable cache checkouts, after provider and
///   last-access checks. `misses` counts nonempty lookup attempts without a
///   usable block, including exact bypasses and failed upstream attempts.
///   `hits + misses` counts lookup decisions; empty requests are omitted.
/// - `upstream` and `header_allocs` count newly installed blocks, not attempts.
/// - `returns` counts client returns successfully retained in the cache.
///   Rejected returns retire instead. Internal reinsertion changes neither this
///   counter nor its maintenance gate.
/// - `evictions` counts explicit ready-slot retirement by pressure, policy or
///   trimming. `header_destroys` counts all headers retired while the pool is
///   alive, including rejected returns and incompatible or failed cache takes.
///   Header destruction does not prove physical release of foreign backing or
///   an unconfirmed VM release. Pool shutdown is outside these event counters.
// `classes` ends on a cache line. Charge counters and event shards follow
// on their own lines so probes and statistics do not share slot lines.
#[repr(C)]
pub struct Pool {
    classes: [Bowl; CLASS_COUNT],
    /// Exact-size blocks larger than the 64 MiB class ceiling. Charged to the
    /// same cache cap as class bowls. Not a process-wide mutex.
    large: Bowl,
    accounts: PoolAccounts,
    stats: StatTable,
    allocator: HostAllocator,
    /// Next ready slot in `ready_bowls` order, including empty slots.
    slot_cursor: AtomicUsize,
    #[cfg(test)]
    cache_return_gate: OnceLock<tests::support::CacheReturnGate>,
    #[cfg(feature = "validation")]
    direct_upstream: AtomicBool,
    #[cfg(feature = "validation")]
    preserve_incompatible: AtomicBool,
    #[cfg(feature = "validation")]
    most_recent_first: AtomicBool,
}

impl Pool {
    /// Creates a shared pool with the default memory policy and Rust host allocator.
    pub fn new() -> Arc<Self> {
        Self::from_policy(MemoryPolicy::DEFAULT)
    }

    pub(crate) fn from_policy(policy: MemoryPolicy) -> Arc<Self> {
        Self::from_allocator(policy, HostAllocator::GLOBAL)
    }

    pub(crate) fn from_allocator(policy: MemoryPolicy, allocator: HostAllocator) -> Arc<Self> {
        Arc::new(Self {
            classes: array::from_fn(|_| Bowl::empty()),
            large: Bowl::empty(),
            accounts: PoolAccounts::new(policy),
            stats: StatTable::new(),
            allocator,
            slot_cursor: AtomicUsize::new(0),
            #[cfg(test)]
            cache_return_gate: OnceLock::new(),
            #[cfg(feature = "validation")]
            direct_upstream: AtomicBool::new(false),
            #[cfg(feature = "validation")]
            preserve_incompatible: AtomicBool::new(false),
            #[cfg(feature = "validation")]
            most_recent_first: AtomicBool::new(false),
        })
    }

    /// Installed host backing policy, shared by every client of this pool.
    #[inline]
    pub const fn host_allocator(&self) -> HostAllocatorKind {
        self.allocator.kind()
    }

    #[cfg(test)]
    fn with_cache_cap(cache_cap: usize) -> Arc<Self> {
        Self::from_policy(MemoryPolicy::with_limits(usize::MAX, cache_cap))
    }

    /// Checks out an exclusive host buffer, reusing a cached block or allocating a new one.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Allocation`](crate::error::ErrorKind::Allocation) when the backing
    /// limit cannot be met after bounded eviction, or when the host allocator fails.
    pub(crate) fn checkout(
        self: &Arc<Self>,
        request: &AllocationRequest,
    ) -> Result<Allocation, TensorError> {
        self.checkout_unique(request)
    }

    #[cfg(feature = "validation")]
    pub(crate) fn use_direct_upstream(&self) {
        self.direct_upstream.store(true, Ordering::Relaxed);
    }

    /// Exclusive storage retains its issuing pool even before shared publication.
    pub(crate) fn checkout_unique(
        self: &Arc<Self>,
        request: &AllocationRequest,
    ) -> Result<Allocation, TensorError> {
        self.checkout_scoped(request)
            .map(ScopedAllocation::into_owned)
    }

    /// Borrowed scratch returns directly to this pool; only promotion may escape.
    pub(in crate::memory) fn checkout_scoped<'pool>(
        self: &'pool Arc<Self>,
        request: &AllocationRequest,
    ) -> Result<ScopedAllocation<'pool>, TensorError> {
        self.checkout_scoped_at(request, (false, NumaLocation::Unknown))
    }

    /// Fresh block whose capacity is `request.bytes`.
    ///
    /// Skips size-class bowls. The same `Block` allocator as a waste-bypass
    /// checkout; a class-rounded neighbor is not reused.
    pub(crate) fn checkout_unique_exact(
        self: &Arc<Self>,
        request: &AllocationRequest,
    ) -> Result<Allocation, TensorError> {
        self.checkout_scoped_at(request, (true, NumaLocation::Unknown))
            .map(ScopedAllocation::into_owned)
    }

    /// Locality is a preference, never a distinct CPU allocation domain.
    pub(crate) fn checkout_preferred(
        self: &Arc<Self>,
        request: &AllocationRequest,
        preferred: NumaLocation,
    ) -> Result<Allocation, TensorError> {
        self.checkout_scoped_at(request, (false, preferred))
            .map(ScopedAllocation::into_owned)
    }

    pub(crate) fn checkout_unique_preferred(
        self: &Arc<Self>,
        request: &AllocationRequest,
        preferred: NumaLocation,
    ) -> Result<Allocation, TensorError> {
        self.checkout_preferred(request, preferred)
    }

    fn checkout_scoped_at(
        self: &Arc<Self>,
        request: &AllocationRequest,
        (exact, preferred): (bool, NumaLocation),
    ) -> Result<ScopedAllocation<'_>, TensorError> {
        if request.kind != MemoryKind::Host || request.device.memory_domain() != MemoryDomain::Host
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "host pool requires host allocation request",
            ));
        }
        if request.bytes == 0 {
            return Allocation::allocate_host(0, request.alignment, request.device)
                .map(|allocation| ScopedAllocation::new(allocation, self));
        }

        #[cfg(feature = "validation")]
        let exact = exact || self.direct_upstream.load(Ordering::Relaxed);
        if !exact
            && let Some(mut block) = if preferred == NumaLocation::Unknown {
                self.take(request, None)
            } else {
                self.take_local(request, preferred)
            }
        {
            let charge = block.charge();
            block.note_requested(request.bytes);
            drop(block.take_pool());
            let allocation = ScopedAllocation::new(Allocation::from_block(block), self);
            self.accounts.note_requested(request.bytes);
            if self.stats.note_take() {
                let live = self.accounts.requested_live_bytes();
                self.offer_maintenance(live, charge);
            }

            return Ok(allocation);
        }

        let maintain = self.stats.note_miss();
        let mut allocation = self.checkout_fresh(request, exact)?;
        allocation.prefer_placement(preferred);
        if maintain {
            let charge = allocation.allocation().charge();
            let live = self.accounts.requested_live_bytes();
            self.offer_maintenance(live, charge);
        }

        Ok(allocation)
    }

    pub(crate) fn release_requested(&self, bytes: usize) {
        self.accounts.release_requested(bytes);
    }

    pub(crate) fn note_escaping_arc(&self) {
        self.stats.note_escaping_arc();
    }

    /// Test-only limit replacement preserves the installed retention mode.
    #[cfg(test)]
    pub(crate) fn set_limits(&self, backing_limit: usize, cache_limit: usize) {
        self.accounts
            .policy
            .replace_limits(backing_limit, cache_limit);
        self.drain_excess_ready();
    }

    /// Commits backing/cache ceilings, retention mode and target in one serial
    /// update. Admission uses committed snapshots and revalidates reservations.
    /// Draining and provider destruction occur after the update guard drops;
    /// live checkouts remain valid. Switching to adaptive keeps the current
    /// target unless the cache ceiling rises, which restarts retention.
    pub(crate) fn set_policy(&self, policy: MemoryPolicy) {
        self.accounts.policy.replace(policy);
        self.drain_excess_ready();
    }

    /// Effective policy shared by every owner of this pool.
    #[inline]
    pub(crate) fn memory_policy(&self) -> MemoryPolicy {
        self.accounts.policy.snapshot().policy()
    }

    #[inline]
    pub(crate) fn memory_stats(&self) -> MemoryStats {
        self.accounts.stats()
    }

    #[inline]
    pub(crate) fn diagnostics(&self) -> PoolDiagnostics {
        let (peak_installed, peak_charged) = self.accounts.peaks();
        self.stats.diagnostics(peak_installed, peak_charged)
    }

    /// Short prelaunch feasibility reservation. Numeric work cannot run under it.
    #[inline]
    pub(crate) fn check_capacity(&self, bytes: usize) -> Result<(), TensorError> {
        drop(self.reserve_backing(bytes)?);
        Ok(())
    }
}

const STAT_SHARDS: usize = 16;
static NEXT_STAT_SHARD: AtomicUsize = AtomicUsize::new(0);

/// Ten counters (80 B) padded by the alignment to one 128 B adjacent-line
/// prefetch pair, so no two shards share a line or a pair. The two maintenance
/// counters move only on the 256-event gate, not on every checkout. `takes` is
/// also the hit count: every usable cache checkout is one take and one hit.
#[repr(C, align(128))]
struct StatShard {
    takes: AtomicU64,
    misses: AtomicU64,
    returns: AtomicU64,
    upstream: AtomicU64,
    evictions: AtomicU64,
    header_allocs: AtomicU64,
    header_destroys: AtomicU64,
    escaping_arcs: AtomicU64,
    maintenance_opportunities: AtomicU64,
    slots_inspected: AtomicU64,
}

struct StatTable {
    shards: [StatShard; STAT_SHARDS],
}

impl StatShard {
    const fn new() -> Self {
        Self {
            takes: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            returns: AtomicU64::new(0),
            upstream: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            header_allocs: AtomicU64::new(0),
            header_destroys: AtomicU64::new(0),
            escaping_arcs: AtomicU64::new(0),
            maintenance_opportunities: AtomicU64::new(0),
            slots_inspected: AtomicU64::new(0),
        }
    }
}

const MAINTENANCE_STRIDE: u64 = 256;

#[inline]
fn maintenance_due(previous: u64) -> bool {
    previous.wrapping_add(1).is_multiple_of(MAINTENANCE_STRIDE)
}

impl StatTable {
    const fn new() -> Self {
        Self {
            shards: [const { StatShard::new() }; STAT_SHARDS],
        }
    }

    /// Round-robin shard fixed on a thread's first event: one process-wide RMW
    /// per thread, then TLS reads only.
    fn shard(&self) -> &StatShard {
        thread_local! {
            static KEY: Cell<u8> = const { Cell::new(0) };
        }

        let current = KEY.get();
        let index = if current != 0 {
            usize::from(current - 1)
        } else {
            let assigned = NEXT_STAT_SHARD.fetch_add(1, Ordering::Relaxed) % STAT_SHARDS;
            KEY.set(assigned as u8 + 1);
            assigned
        };
        &self.shards[index]
    }

    /// A usable cache checkout, after all provider and last-access checks.
    /// `true` when this shard's take counter crossed a maintenance boundary.
    /// The one counter reports as both `takes` and `hits`.
    #[must_use]
    pub(super) fn note_take(&self) -> bool {
        let previous = self.shard().takes.fetch_add(1, Ordering::Relaxed);
        maintenance_due(previous)
    }

    /// `true` when this shard's miss counter crossed a maintenance boundary.
    #[must_use]
    pub(super) fn note_miss(&self) -> bool {
        let previous = self.shard().misses.fetch_add(1, Ordering::Relaxed);
        maintenance_due(previous)
    }

    /// `true` when this shard's return counter crossed a maintenance boundary.
    #[must_use]
    pub(super) fn note_return(&self) -> bool {
        let previous = self.shard().returns.fetch_add(1, Ordering::Relaxed);
        maintenance_due(previous)
    }

    pub(super) fn note_maintenance(&self, slots: u64) {
        let shard = self.shard();
        shard
            .maintenance_opportunities
            .fetch_add(1, Ordering::Relaxed);
        shard.slots_inspected.fetch_add(slots, Ordering::Relaxed);
    }

    pub(super) fn note_upstream(&self) {
        self.shard().upstream.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_eviction(&self) {
        self.shard().evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_header_alloc(&self) {
        self.shard().header_allocs.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_header_destroy(&self) {
        self.shard().header_destroys.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_escaping_arc(&self) {
        self.shard().escaping_arcs.fetch_add(1, Ordering::Relaxed);
    }

    fn diagnostics(&self, peak_installed: usize, peak_charged: usize) -> PoolDiagnostics {
        let mut totals = PoolDiagnostics {
            upstream: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            takes: 0,
            returns: 0,
            header_allocs: 0,
            header_destroys: 0,
            escaping_arcs: 0,
            maintenance_opportunities: 0,
            slots_inspected: 0,
            peak_installed,
            peak_charged,
        };

        for shard in &self.shards {
            totals.upstream += shard.upstream.load(Ordering::Relaxed);
            totals.misses += shard.misses.load(Ordering::Relaxed);
            totals.evictions += shard.evictions.load(Ordering::Relaxed);
            totals.takes += shard.takes.load(Ordering::Relaxed);
            totals.returns += shard.returns.load(Ordering::Relaxed);
            totals.header_allocs += shard.header_allocs.load(Ordering::Relaxed);
            totals.header_destroys += shard.header_destroys.load(Ordering::Relaxed);
            totals.escaping_arcs += shard.escaping_arcs.load(Ordering::Relaxed);
            totals.maintenance_opportunities +=
                shard.maintenance_opportunities.load(Ordering::Relaxed);
            totals.slots_inspected += shard.slots_inspected.load(Ordering::Relaxed);
        }
        totals.hits = totals.takes;

        totals
    }
}

/// Alignment requested for a tensor payload: the element alignment, raised to
/// 64 bytes for payloads of at least one cache line so the base does not split
/// a line. A dtype aligned above 64 bytes keeps its own alignment.
#[inline]
pub(crate) const fn payload_alignment(bytes: usize, element_alignment: usize) -> usize {
    if bytes >= 64 && element_alignment < 64 {
        64
    } else {
        element_alignment
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Pool>();
const _: () = assert_send_sync::<AllocationRequest>();

#[cfg(test)]
mod tests;
