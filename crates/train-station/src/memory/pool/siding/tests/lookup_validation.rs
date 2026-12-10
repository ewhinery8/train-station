//! P5 experiment: a last-return hint orders class takes backwards, retaining
//! the incumbent publication, domain, budget and locality checks. The hint
//! removes one cursor RMW per take and may shrink a steady loop's working set.
//! A burst without returns can instead rescan holes; contention can concentrate
//! attempts on one slot. B1–B5 must compare completed warm/contended calls and
//! tails with this test-only observer absent before selecting a new default.
//! Direct class indexing is a separate experiment; both searches stay intact.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::{Arc, Barrier};

use crate::memory::pool::siding::{SLOT_COUNT, cache_class};
use crate::memory::pool::tests::support::{policy_pool, request};
use crate::memory::{MemoryStats, NumaLocation, Pool};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(in super::super) struct Counts {
    pub(in super::super) take_scanned: usize,
    pub(in super::super) take_acquired: usize,
    pub(in super::super) return_scanned: usize,
    pub(in super::super) slot_rmws: usize,
    pub(in super::super) class_lookups: usize,
    pub(in super::super) class_entries: usize,
}

thread_local! {
    static COUNTS: Cell<Option<Counts>> = const { Cell::new(None) };
}

pub(in super::super) fn record(update: impl FnOnce(&mut Counts)) {
    if let Some(mut counts) = COUNTS.get() {
        update(&mut counts);
        COUNTS.set(Some(counts));
    }
}

#[derive(Debug)]
struct Recording;

impl Drop for Recording {
    fn drop(&mut self) {
        COUNTS.set(None);
    }
}

fn capture(action: impl FnOnce()) -> Counts {
    assert!(COUNTS.replace(Some(Counts::default())).is_none());
    let recording = Recording;
    action();
    let counts = COUNTS.get().expect("active recording");
    drop(recording);

    counts
}

const CYCLES: usize = SLOT_COUNT;
const BYTES: usize = 256;

fn experiment_pool(recent_first: bool) -> Arc<Pool> {
    let pool = policy_pool(BYTES * SLOT_COUNT, BYTES * SLOT_COUNT);
    pool.freeze_retention();
    pool.set_most_recent_first_for_validation(recent_first);
    pool
}

fn seed(pool: &Arc<Pool>, count: usize, preferred: NumaLocation) {
    let request = request(BYTES, 64);
    let allocations: Vec<_> = (0..count)
        .map(|_| {
            pool.checkout_scoped_at(&request, (false, preferred))
                .expect("seed backing")
        })
        .collect();

    for allocation in allocations {
        drop(allocation);
    }
}

fn warm_cycles(pool: &Arc<Pool>, preferred: NumaLocation) -> (Counts, usize) {
    let request = request(BYTES, 64);
    let mut headers = BTreeSet::new();
    let before = pool.diagnostics();
    let counts = capture(|| {
        for _ in 0..CYCLES {
            let allocation = pool
                .checkout_scoped_at(&request, (false, preferred))
                .expect("warm scoped hit");

            if preferred != NumaLocation::Unknown {
                let placement = allocation.allocation().placement();
                assert_eq!(placement.preferred, preferred);
                assert_eq!(placement.observed, NumaLocation::Unknown);
            }
            headers.insert(allocation.allocation().header_identity().unwrap().addr());
            drop(allocation);
        }
    });

    let after = pool.diagnostics();
    assert_eq!(after.hits - before.hits, CYCLES as u64);
    assert_eq!(after.returns - before.returns, CYCLES as u64);
    assert_eq!(after.upstream, before.upstream);
    assert_eq!(after.header_destroys, before.header_destroys);
    assert_eq!(
        after.maintenance_opportunities,
        before.maintenance_opportunities
    );

    assert_eq!(counts.class_lookups, 2 * CYCLES);
    let class = cache_class(BYTES, 64, pool.accounts.waste()).unwrap();
    assert_eq!(counts.class_entries, 2 * CYCLES * (class.index + 1));

    (counts, headers.len())
}

#[test]
fn warm_lookup_probe_counts() {
    for recent_first in [false, true] {
        let single = experiment_pool(recent_first);
        seed(&single, 1, NumaLocation::Unknown);
        let (counts, headers) = warm_cycles(&single, NumaLocation::Unknown);

        assert_eq!(
            counts.take_scanned,
            CYCLES * if recent_first { 1 } else { SLOT_COUNT }
        );
        assert_eq!(counts.take_acquired, CYCLES);
        assert_eq!(counts.return_scanned, CYCLES);
        assert_eq!(counts.slot_rmws, CYCLES * if recent_first { 3 } else { 4 });
        // Source-derived minimum, not an instruction trace: cached debit/reserve,
        // requested add/sub and take/return add six RMWs per scoped cycle (one
        // counter reports takes and hits). Cache-reservation CAS may retry; no
        // promotion or maintenance occurs here.
        assert_eq!(
            counts.slot_rmws / CYCLES + 6,
            if recent_first { 9 } else { 10 }
        );
        assert_eq!(headers, 1);
        assert_eq!(
            single.memory_stats(),
            MemoryStats::new(BYTES, BYTES, BYTES, 0)
        );

        let full = experiment_pool(recent_first);
        seed(&full, SLOT_COUNT, NumaLocation::Unknown);
        let (counts, headers) = warm_cycles(&full, NumaLocation::Unknown);

        assert_eq!(counts.take_scanned, CYCLES);
        assert_eq!(counts.take_acquired, CYCLES);
        assert_eq!(
            counts.return_scanned,
            if recent_first {
                SLOT_COUNT * (SLOT_COUNT + 1) / 2
            } else {
                SLOT_COUNT * CYCLES
            }
        );
        assert_eq!(counts.slot_rmws, CYCLES * if recent_first { 3 } else { 4 });
        assert_eq!(headers, if recent_first { 1 } else { SLOT_COUNT / 2 });

        // A matching preference with unknown physical placement costs one, not
        // zero. It must not stop the ranked search before an observed-local entry.
        let preferred = experiment_pool(recent_first);
        seed(&preferred, SLOT_COUNT, NumaLocation::Node(0));
        let (counts, _) = warm_cycles(&preferred, NumaLocation::Node(0));

        assert_eq!(counts.take_scanned, CYCLES * SLOT_COUNT);
        assert_eq!(counts.take_acquired, CYCLES * SLOT_COUNT);
        assert_eq!(
            counts.slot_rmws,
            CYCLES * (2 * SLOT_COUNT + if recent_first { 1 } else { 2 })
        );
        assert_eq!(preferred.diagnostics().header_allocs, SLOT_COUNT as u64);
    }
}

#[test]
fn return_hint_burst_keeps_every_header_and_exposes_rescans() {
    for recent_first in [false, true] {
        let pool = experiment_pool(recent_first);
        seed(&pool, SLOT_COUNT, NumaLocation::Unknown);
        let request = request(BYTES, 64);
        let mut allocations = Vec::with_capacity(SLOT_COUNT);

        let counts = capture(|| {
            for _ in 0..SLOT_COUNT {
                allocations.push(pool.checkout_scoped(&request).expect("burst hit"));
            }
        });

        let headers: BTreeSet<_> = allocations
            .iter()
            .map(|allocation| allocation.allocation().header_identity().unwrap().addr())
            .collect();

        assert_eq!(headers.len(), SLOT_COUNT);
        assert_eq!(counts.take_acquired, SLOT_COUNT);
        assert_eq!(
            counts.take_scanned,
            if recent_first {
                SLOT_COUNT * (SLOT_COUNT + 1) / 2
            } else {
                SLOT_COUNT
            }
        );
        assert_eq!(counts.class_lookups, SLOT_COUNT);
        assert_eq!(
            pool.memory_stats(),
            MemoryStats::new(
                BYTES * SLOT_COUNT,
                BYTES * SLOT_COUNT,
                0,
                BYTES * SLOT_COUNT
            )
        );

        drop(allocations);
        assert_eq!(pool.trim_ready(), BYTES * SLOT_COUNT);
        assert_eq!(pool.memory_stats(), MemoryStats::new(0, 0, 0, 0));
        assert_eq!(pool.diagnostics().header_destroys, SLOT_COUNT as u64);
    }
}

#[test]
fn return_hint_follows_cross_thread_publication() {
    for recent_first in [false, true] {
        let pool = experiment_pool(recent_first);
        let request = request(BYTES, 64);
        let mut allocation = pool.checkout(&request).unwrap();
        let header = allocation.header_identity();

        // SAFETY: the unique nonempty checkout owns this byte until publication.
        unsafe { allocation.as_mut_ptr().write(0xa5) };

        let counts = std::thread::spawn(move || capture(|| drop(allocation)))
            .join()
            .unwrap();

        assert_eq!(counts.return_scanned, 1);
        assert_eq!(counts.slot_rmws, 2);

        let counts = capture(|| {
            let allocation = pool.checkout_scoped(&request).unwrap();
            assert_eq!(allocation.allocation().header_identity(), header);
            // SAFETY: the slot Acquire CAS transferred the initialized byte.
            assert_eq!(unsafe { allocation.allocation().as_ptr().read() }, 0xa5);
            drop(allocation);
        });

        assert_eq!(
            counts.take_scanned,
            if recent_first { 1 } else { SLOT_COUNT }
        );
        assert_eq!(counts.take_acquired, 1);
        assert_eq!(pool.upstream_count(), 1);
        assert_eq!(pool.trim_ready(), BYTES);
    }
}

#[test]
fn return_hint_preserves_exclusive_ownership_under_contention() {
    for recent_first in [false, true] {
        let pool = experiment_pool(recent_first);
        let barrier = Barrier::new(4);

        std::thread::scope(|scope| {
            for worker in 0..4u8 {
                let pool = &pool;
                let barrier = &barrier;

                scope.spawn(move || {
                    let request = request(BYTES, 64);
                    barrier.wait();

                    for _ in 0..64 {
                        let allocation = pool.checkout_scoped(&request).unwrap();
                        let address = allocation.allocation().as_ptr().cast_mut();

                        // SAFETY: unique nonempty host checkout; the yield retains
                        // ownership, so another worker cannot overwrite this byte.
                        unsafe { address.write(worker) };
                        std::thread::yield_now();

                        // SAFETY: this still-live checkout initialized the byte.
                        assert_eq!(unsafe { address.read() }, worker);
                    }
                });
            }
        });

        let before = pool.memory_stats();
        assert_eq!(before.requested_live_bytes(), 0);
        assert_eq!(before.cached_charge(), before.installed_backing());
        assert_eq!(pool.trim_ready(), before.cached_charge());

        let after = pool.diagnostics();
        assert_eq!(after.header_allocs, after.header_destroys);
        assert_eq!(pool.memory_stats(), MemoryStats::new(0, 0, 0, 0));
    }
}
