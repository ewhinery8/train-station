//! Class publication guarantees and original allocation-layout preservation.

use crate::ErrorKind;
use crate::memory::headers::live_header_count;
use crate::memory::pool::tests::support::{
    allocation_error, assert_stats, layout_size, policy_pool, request,
};
use crate::memory::{Allocation, MemoryStats, NumaLocation, StorageLease};

#[test]
fn small_class_reuses_thirty_three_through_sixty_three_bytes() {
    for preferred in [NumaLocation::Unknown, NumaLocation::Node(0)] {
        for bytes in 32..=64 {
            for alignment in [4, 64] {
                let pool = policy_pool(64, 64);
                let requested = request(bytes, alignment);
                let capacity = bytes.next_power_of_two();
                let allocated_alignment = if capacity == 64 { 64 } else { alignment };
                let charge = layout_size(capacity, allocated_alignment);
                assert_eq!(pool.checkout_charge(&requested).unwrap(), charge);
                let mut identity = None;

                for _ in 0..4 {
                    let allocation = pool.checkout_preferred(&requested, preferred).unwrap();
                    let current = (allocation.header_identity(), allocation.as_ptr());

                    if let Some(previous) = identity {
                        assert_eq!(current, previous);
                    }
                    identity = Some(current);
                    assert_eq!(allocation.capacity(), capacity);
                    assert_eq!(allocation.charge(), charge);
                    assert_stats(&pool, MemoryStats::new(charge, charge, 0, bytes));

                    let lease = initialized_lease(allocation);
                    assert_eq!(
                        lease.device_handle().request().alignment,
                        allocated_alignment
                    );
                    drop(lease);
                    assert_stats(&pool, MemoryStats::new(charge, charge, charge, 0));
                }

                assert_eq!(pool.upstream_count(), 1);
                assert_eq!(pool.take_count(), 3);
                assert_eq!(pool.return_count(), 4);

                let before = pool.diagnostics();
                let empty = pool.checkout(&request(0, alignment)).unwrap();
                assert!(empty.is_empty());
                drop(empty);
                assert_eq!(pool.diagnostics(), before);
                assert_stats(&pool, MemoryStats::new(charge, charge, charge, 0));

                pool.trim_class(bytes, alignment);
                assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
                assert_eq!(pool.diagnostics().header_allocs, 1);
                assert_eq!(pool.diagnostics().header_destroys, 1);
            }
        }
    }
}

#[test]
fn small_class_keeps_exact_compact_capacity_and_alignment_requirements() {
    for preferred in [NumaLocation::Unknown, NumaLocation::Node(0)] {
        let pool = policy_pool(64, 64);
        let exact = pool.checkout_unique_exact(&request(64, 64)).unwrap();
        let header = exact.header_identity();
        drop(initialized_lease(exact));

        for bytes in [36, 60, 64] {
            let reused = pool
                .checkout_preferred(&request(bytes, 4), preferred)
                .unwrap();
            assert_eq!(reused.header_identity(), header);
            assert_eq!(reused.capacity(), 64);
            assert_eq!(reused.charge(), 64);
            drop(reused);
            assert_stats(&pool, MemoryStats::new(64, 64, 64, 0));
        }

        assert_eq!(pool.upstream_count(), 1);
        assert_eq!(pool.take_count(), 3);
        assert_eq!(pool.trim_ready(), 64);
        assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
    }
}

#[test]
fn small_class_preserves_overalignment_and_hard_limits() {
    for bytes in [32, 36, 60, 64] {
        let pool = policy_pool(128, 128);

        for _ in 0..2 {
            let allocation = pool.checkout(&request(bytes, 128)).unwrap();
            assert_eq!(allocation.capacity(), bytes);
            assert_eq!(allocation.charge(), 128);
            let lease = initialized_lease(allocation);
            assert_eq!(lease.device_handle().request().alignment, 128);
            assert_eq!(lease.as_ptr().addr() % 128, 0);
            drop(lease);
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
        }

        assert_eq!(pool.upstream_count(), 2);
        assert_eq!(pool.take_count(), 0);
    }

    for bytes in [33, 36, 60, 63, 64] {
        let pool = policy_pool(64, 64);
        let live = pool.checkout(&request(bytes, 4)).unwrap();
        let error = allocation_error(pool.checkout(&request(bytes, 4)));
        assert_eq!(error.kind(), ErrorKind::Allocation);
        assert_eq!(pool.upstream_count(), 1);
        assert_stats(&pool, MemoryStats::new(64, 64, 0, bytes));
        drop(live);
        assert_stats(&pool, MemoryStats::new(64, 64, 64, 0));

        let pool = policy_pool(64, 63);

        for _ in 0..2 {
            let allocation = pool.checkout(&request(bytes, 4)).unwrap();
            assert_eq!(allocation.charge(), 64);
            drop(allocation);
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
        }

        assert_eq!(pool.upstream_count(), 2);
        assert_eq!(pool.take_count(), 0);
    }
}

#[test]
fn an_exact_block_returned_to_a_class_never_serves_a_larger_request() {
    for preferred in [NumaLocation::Unknown, NumaLocation::Node(0)] {
        for (capacity, alignment, bytes, required_alignment) in [
            (17, 1, 18, 1),
            (17, 1, 24, 1),
            (17, 1, 32, 1),
            (17, 64, 18, 64),
            (33, 4, 36, 4),
            (36, 64, 60, 4),
            (60, 4, 63, 4),
            (63, 64, 64, 4),
            (64, 4, 36, 4),
            (4097, 64, 4100, 64),
            (64, 1, 64, 64),
            (256, 1, 256, 64),
            (5120, 1, 5120, 64),
        ] {
            let before = live_header_count();
            let pool = policy_pool(1 << 20, 1 << 20);

            let exact = pool
                .checkout_unique_exact(&request(capacity, alignment))
                .expect("exact");
            assert_eq!(exact.capacity(), capacity);
            assert_eq!(exact.charge(), layout_size(capacity, alignment));
            let exact = initialized_lease(exact);
            assert_eq!(exact.device_handle().request().alignment, alignment);
            drop(exact);

            // Reject before publication, regardless of accidental address alignment.
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
            assert_eq!(pool.return_count(), 0);
            assert_eq!(pool.diagnostics().header_destroys, 1);
            assert_eq!(live_header_count(), before);

            let served = pool
                .checkout_preferred(&request(bytes, required_alignment), preferred)
                .expect("class request");
            assert!(served.capacity() >= bytes);
            let charge = served.charge();
            let served = initialized_lease(served);
            let allocated = served.device_handle().request();
            assert!(allocated.alignment >= required_alignment);
            assert_eq!(served.as_ptr().addr() % required_alignment, 0);
            assert_eq!(charge, layout_size(allocated.bytes, allocated.alignment));
            assert_eq!(pool.take_count(), 0);
            assert_eq!(pool.upstream_count(), 2);
            drop(served);

            assert_eq!(pool.trim_ready(), charge);
            assert_eq!(pool.trim_ready(), 0);
            assert_eq!(pool.diagnostics().header_allocs, 2);
            assert_eq!(pool.diagnostics().header_destroys, 2);
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
            assert_eq!(live_header_count(), before);
        }
    }
}

#[test]
fn compatible_exact_and_rounded_blocks_keep_their_layout_on_class_reuse() {
    for preferred in [NumaLocation::Unknown, NumaLocation::Node(0)] {
        for (exact, bytes, alignment, capacity, allocated_alignment) in [
            (true, 8, 1, 8, 1),
            (true, 32, 64, 32, 64),
            (true, 256, 64, 256, 64),
            (false, 17, 1, 32, 1),
            (false, 100, 1, 128, 64),
            (false, 4100, 1, 5120, 64),
        ] {
            let before = live_header_count();
            let pool = policy_pool(1 << 20, 1 << 20);
            let requested = request(bytes, alignment);

            let first = if exact {
                pool.checkout_unique_exact(&requested)
            } else {
                pool.checkout(&requested)
            }
            .expect("initial checkout");
            assert_eq!(first.capacity(), capacity);
            let header = first.header_identity();
            let address = first.as_ptr();
            let charge = layout_size(capacity, allocated_alignment);
            assert_eq!(first.charge(), charge);
            let first = initialized_lease(first);
            assert_eq!(
                first.device_handle().request().alignment,
                allocated_alignment
            );
            drop(first);
            assert_eq!(pool.cached_bytes(), charge);

            let reused = pool
                .checkout_preferred(&request(capacity, allocated_alignment), preferred)
                .expect("compatible class reuse");
            assert_eq!(reused.header_identity(), header);
            assert_eq!(reused.as_ptr(), address);
            assert_eq!(reused.capacity(), capacity);
            assert_eq!(reused.charge(), charge);
            let reused = reused.into_lease();
            assert_eq!(
                reused.device_handle().request().alignment,
                allocated_alignment
            );
            assert_eq!(pool.take_count(), 1);
            assert_eq!(pool.upstream_count(), 1);
            drop(reused);

            assert_eq!(pool.trim_ready(), charge);
            assert_eq!(pool.trim_ready(), 0);
            assert_eq!(pool.diagnostics().header_allocs, 1);
            assert_eq!(pool.diagnostics().header_destroys, 1);
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
            assert_eq!(live_header_count(), before);
        }
    }
}

fn initialized_lease(mut allocation: Allocation) -> StorageLease {
    // SAFETY: the unique host checkout owns its entire nonempty capacity.
    unsafe {
        allocation
            .as_mut_ptr()
            .write_bytes(0, allocation.capacity())
    };
    allocation.into_lease()
}
