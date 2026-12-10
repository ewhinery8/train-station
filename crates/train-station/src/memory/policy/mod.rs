//! Validated backing and cache budgets, plus the pool's charge counters.
//!
//! Counters describe buffer capacity (whole extents for VM backing), not RSS.
//!
//! # Which budget measures what
//!
//! These scopes overlap. They are not additive components of a process total.
//!
//! | Figure | Scope | Governed by |
//! |---|---|---|
//! | requested | logical checkout bytes of live buffers | none; a diagnostic |
//! | installed | full capacity of live or ready blocks, including padding and whole VM extents; unconfirmed VM/device releases and device backing held by escaped handles remain installed | included in `backing_charge` |
//! | `backing_charge` | installed backing plus outstanding acquisition reservations | `MemoryPolicy::backing_limit` |
//! | cached | ready capacity plus cache admission reservations, already included in pool backing | `MemoryPolicy::cache_limit` and retention |
//! | packed-operand cache | leases held by that cache, a subset of installed backing while held | `packed_cache_limits` |
//! | plan cache | retained artifact bytes of one runtime owner | `plan_cache_limit` |
//! | native code | executable mappings made by a generator, counted as whole pages inside the plan artifact's bytes, never in this pool | `CompileLimits::bytes`, `plan_cache_limit` |
//!
//! A pack's bytes are already inside `backing_charge`: adding `PackedCacheStats::cache_bytes`
//! to it counts that storage twice. Plan and code bytes are separate stores: clearing the
//! plan cache leaves pool charges unchanged, and an executable the application still holds
//! keeps its code mapped after the cache drops its reference. Headers, graph metadata, worker
//! stacks, tuning records and the application's own allocations belong to no pool budget, and
//! none of these figures is resident, committed or private bytes. A global allocator can keep
//! pages after a valid free. Linux overcommit and demand paging separate virtual allocation
//! from residency; Windows reserve/commit charges commitment before physical first touch.
//! Measure footprint with OS counters
//! around the pool's own counts, as the memory recipes test lists.

#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{ErrorKind, TensorError};

mod reservation;
mod shared;
pub(super) use reservation::ReservationGuard;
use shared::SharedPolicy;

/// Ready-cache cap. Its 56 MiB mixed working set fit here and was cut
/// by every smaller cap that stage measured.
pub(crate) const DEFAULT_CACHE_LIMIT: usize = 64 * 1024 * 1024;

const WASTE_NUMERATOR: u32 = 2;
const WASTE_DENOMINATOR: u32 = 1;

/// Size-class waste ceiling already used by the pool: class bytes ≤ 2× request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct WasteRatio {
    numerator: u32,
    denominator: u32,
}

impl WasteRatio {
    /// `rounded` bytes are admissible when they stay within `numerator/denominator`
    /// of the request. A product that overflows the request side does not reject.
    #[inline]
    pub(super) const fn admits(self, bytes: usize, rounded: usize) -> bool {
        let Some(limit) = bytes.checked_mul(self.numerator as usize) else {
            return true;
        };
        match rounded.checked_mul(self.denominator as usize) {
            Some(scaled) => scaled <= limit,
            None => false,
        }
    }
}

/// How the pool sizes ready-block retention below the hard cache limit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum RetentionMode {
    /// The retained-bytes target follows recent demand and halves when demand
    /// falls, never exceeding the cache limit. Today's behavior.
    #[default]
    Adaptive,
    /// The target is always the cache limit: ready blocks are retained until
    /// that hard limit, and idle contraction happens only through `trim_memory`.
    Fixed,
}

/// Backing budget, ready-cache budget, retention mode, and the pool's size-class waste ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MemoryPolicy {
    backing_limit: usize,
    cache_limit: usize,
    retention: RetentionMode,
    waste_numerator: u32,
    waste_denominator: u32,
}

impl MemoryPolicy {
    /// Unbounded backing, 64 MiB ready cache, adaptive retention, waste ceiling 2/1.
    pub const DEFAULT: Self = Self::unbounded();

    /// No library backing cap, with a finite 64 MiB adaptive ready cache.
    ///
    /// The backing limit is represented by `usize::MAX`. Address-space and host
    /// allocator failures still return [`ErrorKind::Allocation`]. This is a
    /// per-pool policy, not a process-wide memory guarantee or an eager allocation.
    #[inline]
    pub const fn unbounded() -> Self {
        Self::with_limits(usize::MAX, DEFAULT_CACHE_LIMIT)
    }

    /// Validates `cache_limit <= backing_limit` and records adaptive retention
    /// and waste ceiling 2/1.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Allocation`] when the cache limit exceeds the backing limit.
    pub fn bounded(backing_limit: usize, cache_limit: usize) -> Result<Self, TensorError> {
        if cache_limit > backing_limit {
            return Err(TensorError::new(
                ErrorKind::Allocation,
                "cache limit exceeds backing limit",
            ));
        }

        Ok(Self::with_limits(backing_limit, cache_limit))
    }

    #[inline]
    pub(crate) const fn with_limits(backing_limit: usize, cache_limit: usize) -> Self {
        Self {
            backing_limit,
            cache_limit,
            retention: RetentionMode::Adaptive,
            waste_numerator: WASTE_NUMERATOR,
            waste_denominator: WASTE_DENOMINATOR,
        }
    }

    /// The same limits with the given retention mode.
    #[inline]
    #[must_use]
    pub const fn with_retention(mut self, retention: RetentionMode) -> Self {
        self.retention = retention;
        self
    }

    #[inline]
    /// Maximum installed backing plus outstanding acquisition reservations in bytes.
    pub const fn backing_limit(&self) -> usize {
        self.backing_limit
    }

    #[inline]
    /// Hard ready-cache admission ceiling in bytes.
    pub const fn cache_limit(&self) -> usize {
        self.cache_limit
    }

    #[inline]
    /// Policy for the soft ready-retention target below the cache ceiling.
    pub const fn retention(&self) -> RetentionMode {
        self.retention
    }

    #[inline]
    /// Numerator of the allowed size-class bytes to requested bytes ratio.
    pub const fn waste_numerator(&self) -> u32 {
        self.waste_numerator
    }

    #[inline]
    /// Denominator of the allowed size-class bytes to requested bytes ratio.
    pub const fn waste_denominator(&self) -> u32 {
        self.waste_denominator
    }

    #[inline]
    pub(super) const fn waste(self) -> WasteRatio {
        WasteRatio {
            numerator: self.waste_numerator,
            denominator: self.waste_denominator,
        }
    }
}

/// One sample of pool charges. Not an ownership partition: concurrent loads can tear.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MemoryStats {
    backing_charge: usize,
    installed_backing: usize,
    cached_charge: usize,
    requested_live_bytes: usize,
}

impl MemoryStats {
    /// Four snapshot fields; they are one value, not four independent arguments.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) const fn new(
        backing_charge: usize,
        installed_backing: usize,
        cached_charge: usize,
        requested_live_bytes: usize,
    ) -> Self {
        Self {
            backing_charge,
            installed_backing,
            cached_charge,
            requested_live_bytes,
        }
    }

    /// Installed backing charge plus outstanding reservations: the one figure
    /// `MemoryPolicy::backing_limit` bounds. It already contains cached and packed
    /// storage; do not add them to it.
    #[inline]
    pub const fn backing_charge(&self) -> usize {
        self.backing_charge
    }

    /// Backing charge of checked-out or ready buffers, including full VM extents.
    /// Unconfirmed VM/device releases stay charged until pool destruction.
    /// Escaped device handles stay charged through confirmed last-owner release.
    #[inline]
    pub const fn installed_backing(&self) -> usize {
        self.installed_backing
    }

    /// Ready capacity plus cache admission reservations. A subset of the installed
    /// backing, not an addition to it.
    #[inline]
    pub const fn cached_charge(&self) -> usize {
        self.cached_charge
    }

    /// Logical checkout bytes, excluding class and alignment padding.
    #[inline]
    pub const fn requested_live_bytes(&self) -> usize {
        self.requested_live_bytes
    }
}

/// High-water and event counters. Samples are diagnostics, not a lifetime proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PoolDiagnostics {
    /// Newly installed backing blocks, excluding failed acquisition attempts.
    pub upstream: u64,
    /// Usable ready-cache checkouts after compatibility checks.
    pub hits: u64,
    /// Nonempty lookup decisions without a usable ready block.
    pub misses: u64,
    /// Ready blocks explicitly retired by pressure, policy or trimming.
    pub evictions: u64,
    /// Ready blocks successfully taken for client reuse.
    pub takes: u64,
    /// Client returns successfully retained in the ready cache.
    pub returns: u64,
    /// Fresh `Box<Block>` headers created on upstream checkout.
    pub header_allocs: u64,
    /// Headers destroyed on retire (not warm return).
    pub header_destroys: u64,
    /// Escaping `Arc<Allocation>` publications.
    pub escaping_arcs: u64,
    /// Offers from the per-shard 256-event gate.
    pub maintenance_opportunities: u64,
    /// Ready slots those offers inspected.
    pub slots_inspected: u64,
    /// High-water installed backing charge in bytes.
    pub peak_installed: usize,
    /// High-water backing charge including acquisition reservations in bytes.
    pub peak_charged: usize,
}

/// Atomic charge counters and coherent admission policy for one pool.
pub(super) struct PoolAccounts {
    pub(super) policy: SharedPolicy,
    waste: WasteRatio,
    backing_charge: AtomicUsize,
    installed: AtomicUsize,
    cached_bytes: AtomicUsize,
    requested_live: AtomicUsize,
    peak_installed: AtomicUsize,
    peak_charged: AtomicUsize,
    #[cfg(test)]
    fail_alloc: AtomicBool,
    #[cfg(test)]
    panic_after_reserve: AtomicBool,
}

impl PoolAccounts {
    pub(super) fn new(policy: MemoryPolicy) -> Self {
        Self {
            policy: SharedPolicy::new(policy),
            waste: policy.waste(),
            backing_charge: AtomicUsize::new(0),
            installed: AtomicUsize::new(0),
            cached_bytes: AtomicUsize::new(0),
            requested_live: AtomicUsize::new(0),
            peak_installed: AtomicUsize::new(0),
            peak_charged: AtomicUsize::new(0),
            #[cfg(test)]
            fail_alloc: AtomicBool::new(false),
            #[cfg(test)]
            panic_after_reserve: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(super) const fn waste(&self) -> WasteRatio {
        self.waste
    }

    #[inline]
    pub(super) fn backing_limit(&self) -> usize {
        self.policy.snapshot().policy().backing_limit()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn cache_limit(&self) -> usize {
        self.policy.snapshot().policy().cache_limit()
    }

    #[inline]
    pub(super) fn permits_reuse(&self) -> bool {
        let policy = self.policy.snapshot().policy();
        policy.cache_limit() != 0 && self.installed() <= policy.backing_limit()
    }

    #[inline]
    pub(super) fn installed(&self) -> usize {
        self.installed.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn cached_bytes(&self) -> usize {
        self.cached_bytes.load(Ordering::SeqCst)
    }

    /// Reserves `bytes` against the current backing limit, or leaves the counter unchanged.
    pub(super) fn try_arm(&self, bytes: usize) -> Option<ReservationGuard<'_>> {
        if self.try_reserve_backing(bytes) {
            Some(ReservationGuard::armed(self, bytes))
        } else {
            None
        }
    }

    /// CAS loop re-reads the published limit and revalidates after success so a
    /// replacement that landed between snapshot and CAS cannot over-admit.
    fn try_reserve_backing(&self, bytes: usize) -> bool {
        loop {
            let limit = self.backing_limit();
            let current = self.backing_charge.load(Ordering::Relaxed);

            let Some(next) = admit_charge(current, bytes, limit) else {
                return false;
            };

            match self.backing_charge.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if next > self.backing_limit() {
                        self.backing_charge.fetch_sub(bytes, Ordering::Relaxed);
                        return false;
                    }

                    self.peak_charged.fetch_max(next, Ordering::Relaxed);
                    return true;
                }
                Err(_) => continue,
            }
        }
    }

    fn release_reservation(&self, bytes: usize) {
        self.backing_charge.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub(super) fn publish_installed(&self, bytes: usize) {
        let previous = self.installed.fetch_add(bytes, Ordering::Relaxed);
        self.peak_installed
            .fetch_max(previous.saturating_add(bytes), Ordering::Relaxed);
    }

    pub(super) fn release_installed(&self, bytes: usize) {
        self.installed.fetch_sub(bytes, Ordering::Relaxed);
        self.backing_charge.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Both hard ceilings come from the same committed policy. The soft
    /// retention target applies only during the bounded ready-cache sweep.
    /// Revalidate after CAS; publication also checks for later replacements.
    pub(super) fn try_reserve_cached(&self, bytes: usize) -> bool {
        loop {
            let snapshot = self.policy.snapshot();
            if self.installed() > snapshot.policy().backing_limit() {
                return false;
            }

            let limit = snapshot.policy().cache_limit();
            let current = self.cached_bytes.load(Ordering::Relaxed);
            let Some(next) = admit_charge(current, bytes, limit) else {
                return false;
            };

            match self.cached_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let snapshot = self.policy.snapshot();
                    if self.installed() > snapshot.policy().backing_limit()
                        || next > snapshot.policy().cache_limit()
                    {
                        self.cached_bytes.fetch_sub(bytes, Ordering::Relaxed);
                        return false;
                    }

                    return true;
                }
                Err(_) => continue,
            }
        }
    }

    pub(super) fn release_cached(&self, bytes: usize) {
        self.cached_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn requested_live_bytes(&self) -> usize {
        self.requested_live.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn note_requested(&self, bytes: usize) {
        self.requested_live.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn release_requested(&self, bytes: usize) {
        self.requested_live.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub(super) fn peaks(&self) -> (usize, usize) {
        (
            self.peak_installed.load(Ordering::Relaxed),
            self.peak_charged.load(Ordering::Relaxed),
        )
    }

    pub(super) fn stats(&self) -> MemoryStats {
        MemoryStats::new(
            self.backing_charge.load(Ordering::Relaxed),
            self.installed.load(Ordering::Relaxed),
            self.cached_bytes.load(Ordering::Relaxed),
            self.requested_live.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(super) fn arm_alloc_failure(&self) {
        self.fail_alloc.store(true, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn arm_panic_after_reserve(&self) {
        self.panic_after_reserve.store(true, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn injected_failure(&self) -> Result<(), TensorError> {
        if self.fail_alloc.swap(false, Ordering::Relaxed) {
            return Err(TensorError::new(
                ErrorKind::Allocation,
                "injected allocation failure",
            ));
        }
        if self.panic_after_reserve.swap(false, Ordering::Relaxed) {
            panic!("injected backing reservation unwind");
        }

        Ok(())
    }
}

/// `current + bytes` when the sum fits in `usize` and in `limit`.
pub(super) fn admit_charge(current: usize, bytes: usize, limit: usize) -> Option<usize> {
    let admitted = current.checked_add(bytes)?;
    (admitted <= limit).then_some(admitted)
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<MemoryPolicy>();
const _: () = assert_send_sync::<MemoryStats>();
const _: () = assert_send_sync::<PoolDiagnostics>();

#[cfg(test)]
mod tests;
