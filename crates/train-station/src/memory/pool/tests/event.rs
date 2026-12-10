//! Quiescent event accounting and internal ready-slot reinsertion.

use crate::memory::pool::MAINTENANCE_STRIDE;
use crate::memory::pool::tests::support::{assert_stats, policy_pool, request};
use crate::memory::{AllocationRequest, MemoryStats, NumaLocation};

#[test]
fn large_reinsertion_preserves_events_and_maintenance_gate() {
    let bytes = 64 * 1024 * 1024 + 64;
    let pool = policy_pool(bytes * 3, bytes * 3);
    let request = request(bytes, 64);

    let first = pool
        .checkout_preferred(&request, NumaLocation::Node(0))
        .expect("first placement");
    let second = pool
        .checkout_preferred(&request, NumaLocation::Node(1))
        .expect("second placement");
    let first_address = first.as_ptr();
    drop((first, second));
    let before = pool.diagnostics();
    let incompatible = AllocationRequest {
        bytes: bytes + 64,
        ..request
    };

    // Mismatches restore their reserved slots without recording client events.
    for _ in 0..MAINTENANCE_STRIDE {
        assert!(pool.take(&incompatible, None).is_none());
        assert!(
            pool.take_local(&incompatible, NumaLocation::Node(0))
                .is_none()
        );
    }
    assert_eq!(pool.diagnostics(), before);
    assert_eq!(pool.retention_cursor(), 0);
    assert_eq!(pool.retention_target(), bytes * 3);
    assert_stats(&pool, MemoryStats::new(bytes * 2, bytes * 2, bytes * 2, 0));

    // Both candidates have nonzero locality cost, so every ranked lookup must
    // reinsert one. Repetition crosses the old false client-return gate.
    let cycles = MAINTENANCE_STRIDE / 2;
    for _ in 0..cycles {
        let preferred = pool
            .checkout_preferred(&request, NumaLocation::Node(0))
            .expect("ranked hit");
        assert_eq!(preferred.as_ptr(), first_address);
        drop(preferred);
    }

    let recycled = pool.diagnostics();
    assert_eq!(recycled.hits, before.hits + cycles);
    assert_eq!(recycled.takes, before.takes + cycles);
    assert_eq!(recycled.returns, before.returns + cycles);
    assert_eq!(recycled.misses, before.misses);
    assert_eq!(recycled.upstream, before.upstream);
    assert_eq!(recycled.maintenance_opportunities, 0);
    assert_eq!(recycled.header_destroys, 0);
    assert_eq!(pool.retention_cursor(), 0);
    assert_eq!(pool.retention_target(), bytes * 3);
    assert_eq!(pool.trim_ready(), bytes * 2);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    let retired = pool.diagnostics();
    assert_eq!(retired.evictions, 2);
    assert_eq!(retired.header_allocs, retired.header_destroys);
}
