//! Class restoration preserves identity on both ordinary and NUMA-ranked takes.

use crate::memory::pool::tests::support::policy_pool;
use crate::memory::{AllocationRequest, NumaLocation};
use crate::runtime::{CPU_DEVICE, MemoryKind, Runtime};

#[test]
fn cached_blocks_retain_device_identity_with_domain_restore() {
    for recent_first in [false, true] {
        let pool = policy_pool(256 * 3, 256 * 3);
        pool.set_preserve_incompatible_for_validation(true);
        pool.set_most_recent_first_for_validation(recent_first);

        let mut builder = Runtime::builder();
        let first = builder.register_device(CPU_DEVICE).unwrap();
        let second = builder
            .register_device((CPU_DEVICE).with_context("other"))
            .unwrap();
        let foreign = Runtime::builder().register_device(CPU_DEVICE).unwrap();
        let devices = [first, second, foreign];
        let mut addresses = [0; 3];

        for cycle in 0..3 {
            for (index, device) in devices.into_iter().enumerate() {
                let request = AllocationRequest {
                    bytes: 256,
                    alignment: 64,
                    device,
                    kind: MemoryKind::Host,
                };
                let allocation = if cycle == 1 {
                    pool.checkout_preferred(&request, NumaLocation::Node(0))
                } else {
                    pool.checkout(&request)
                }
                .unwrap();
                assert_eq!(allocation.device(), device);

                if cycle == 0 {
                    addresses[index] = allocation.as_ptr().addr();
                } else {
                    assert_eq!(allocation.as_ptr().addr(), addresses[index]);
                }
                drop(allocation);
            }

            assert_eq!(pool.cached_bytes(), 256 * 3);
        }

        let counters = pool.diagnostics();
        assert_eq!((counters.upstream, counters.misses), (3, 3));
        assert_eq!((counters.hits, counters.takes, counters.returns), (6, 6, 9));
        assert_eq!(counters.header_destroys, 0);
        assert_eq!(counters.maintenance_opportunities, 0);
        assert_eq!(pool.trim_ready(), 256 * 3);
        assert_eq!(pool.memory_stats().backing_charge(), 0);
    }
}
