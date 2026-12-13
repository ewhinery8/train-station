use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use super::{
    AllocationRequest, DeviceInstance, MemoryKind, Pool, RequestDisposition, RipTrack, ScratchPlan,
};
use crate::memory::{MemoryPolicy, MemoryStats};
use crate::plan::scratch::Request;
use crate::{ErrorKind, TensorError};

fn plan() -> ScratchPlan {
    ScratchPlan::new(&[65, 129, 257].map(|bytes| Request {
        disposition: RequestDisposition::PrivateScratch,
        bytes,
        alignment: 64,
        first: 0,
        last: 1,
    }))
    .unwrap()
}

fn failure() -> TensorError {
    TensorError::new(ErrorKind::Allocation, "forced checkout failure")
}

#[test]
fn normal_split_provenance_rounded_charge_and_partial_rollback() {
    let plan = plan();
    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let escaping = pool
        .checkout_unique(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: 64,
            alignment: 64,
            device: DeviceInstance::HOST_CPU,
        })
        .unwrap()
        .into_lease();

    let initial = pool.memory_stats();
    let arcs = pool.diagnostics().escaping_arcs;
    let weak = Arc::weak_count(&pool);
    let strong = Arc::strong_count(&pool);

    pool.arm_alloc_failure();
    let forced = RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();
    assert!(forced.split);
    drop(forced);
    assert_eq!(pool.memory_stats(), initial);

    for split in [false, true] {
        let mut calls = 0;
        let frame = RipTrack::acquire_with(&plan, DeviceInstance::HOST_CPU, |request| {
            calls += 1;
            if split && calls == 1 {
                Err(failure())
            } else {
                pool.checkout_scoped(request)
            }
        })
        .unwrap();

        assert_eq!(frame.split, split);
        assert_eq!(frame.blocks.len(), if split { 3 } else { 1 });

        let sum: usize = frame
            .blocks
            .as_ref()
            .iter()
            .map(|block| block.allocation().charge())
            .sum();

        assert_eq!(
            pool.memory_stats().backing_charge(),
            initial.backing_charge() + sum
        );

        for (index, placement) in plan.placements.iter().enumerate() {
            // SAFETY: each simultaneous binding is disjoint, no reads occur.
            let (ptr, length) = unsafe { frame.region(index) }.unwrap();
            assert_eq!(ptr.addr() % 64, 0);
            let block = frame.blocks.as_ref()[if split { placement.slot } else { 0 }].allocation();
            assert!(ptr.addr() >= block.as_ptr().addr());
            assert!(ptr.addr() + length <= block.as_ptr().addr() + block.capacity());

            // SAFETY: this exact span is unique and remains within one block.
            unsafe {
                ptr.write_bytes(0x6b, length);
            }
        }

        assert_eq!(pool.diagnostics().escaping_arcs, arcs);
        assert_eq!(Arc::weak_count(&pool), weak);
        assert_eq!(Arc::strong_count(&pool), strong);
        assert_eq!(
            pool.memory_stats().installed_backing(),
            initial.installed_backing() + sum
        );
        assert_eq!(
            pool.memory_stats().requested_live_bytes(),
            // Split checkout requests include each planner slot's alignment padding.
            initial.requested_live_bytes() + if split { 128 + 192 + 320 } else { plan.bytes() }
        );

        drop(frame);
        assert_eq!(pool.memory_stats(), initial);
    }

    let mut calls = 0;
    let failed = RipTrack::acquire_with(&plan, DeviceInstance::HOST_CPU, |request| {
        calls += 1;
        if calls == 1 || calls == 3 {
            Err(failure())
        } else {
            pool.checkout_scoped(request)
        }
    });

    assert!(failed.is_err());
    assert_eq!(calls, 3);
    assert_eq!(pool.memory_stats(), initial);

    let capped = Pool::from_policy(MemoryPolicy::bounded(256, 0).unwrap());
    assert!(RipTrack::acquire(&plan, &capped, DeviceInstance::HOST_CPU).is_err());
    assert_eq!(capped.memory_stats().backing_charge(), 0);
    assert_eq!(capped.memory_stats().requested_live_bytes(), 0);

    assert_eq!(escaping.capacity(), 64);
    drop(escaping);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
}

#[test]
fn scoped_checkout_returns_once_on_early_error_unwind_and_promotion() {
    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let foreign = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let empty = MemoryStats::new(0, 0, 0, 0);
    let request = AllocationRequest {
        kind: MemoryKind::Host,
        bytes: 65,
        alignment: 64,
        device: DeviceInstance::HOST_CPU,
    };

    let return_early = || -> Result<(), TensorError> {
        let scoped = pool.checkout_scoped(&request)?;
        assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 0, 65));
        assert_eq!(Arc::weak_count(&pool), 0);
        assert_eq!(Arc::strong_count(&pool), 1);
        assert_eq!(scoped.allocation().capacity(), 128);
        Err(failure())
    };

    assert!(return_early().is_err());
    assert_eq!(pool.memory_stats(), empty);
    assert_eq!(pool.diagnostics().header_destroys, 1);

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _scoped = pool.checkout_scoped(&request).unwrap();
        assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 0, 65));
        panic!("scoped checkout unwind");
    }));
    assert!(unwound.is_err());
    assert_eq!(pool.memory_stats(), empty);
    assert_eq!(pool.diagnostics().header_destroys, 2);

    let scoped = pool.checkout_scoped(&request).unwrap();
    let header = scoped.allocation().header_identity();
    let mut owned = scoped.into_owned();
    assert_eq!(owned.header_identity(), header);
    assert_eq!(Arc::weak_count(&pool), 1);

    // SAFETY: the promoted allocation still exclusively owns its full capacity.
    unsafe { owned.as_mut_ptr().write_bytes(0x6b, owned.capacity()) };

    let lease = owned.into_lease();
    let reader = lease.clone();
    drop(lease);

    assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 0, 65));
    assert_eq!(pool.diagnostics().header_destroys, 2);
    assert_eq!(pool.diagnostics().escaping_arcs, 1);
    assert_eq!(foreign.memory_stats(), empty);
    assert_eq!(foreign.diagnostics().header_allocs, 0);

    drop(reader);
    assert_eq!(pool.memory_stats(), empty);
    assert_eq!(pool.diagnostics().header_allocs, 3);
    assert_eq!(pool.diagnostics().header_destroys, 3);
    assert_eq!(Arc::weak_count(&pool), 0);

    drop(
        pool.checkout_scoped(&AllocationRequest {
            bytes: 0,
            ..request
        })
        .unwrap(),
    );
    assert_eq!(pool.memory_stats(), empty);
    assert_eq!(pool.diagnostics().header_allocs, 3);
}

#[test]
fn scratch_partial_acquisition_unwind_returns_every_block() {
    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let plan = plan();
    let mut calls = 0;

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _frame = RipTrack::acquire_with(&plan, DeviceInstance::HOST_CPU, |request| {
            calls += 1;
            match calls {
                1 => Err(failure()),
                2 => pool.checkout_scoped(request),
                _ => panic!("partial scratch acquisition unwind"),
            }
        });
    }));

    assert!(unwound.is_err());
    assert_eq!(calls, 3);
    assert_eq!(pool.memory_stats(), MemoryStats::new(0, 0, 0, 0));
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().header_destroys, 1);
    assert_eq!(Arc::weak_count(&pool), 0);
    assert_eq!(Arc::strong_count(&pool), 1);
}

#[test]
fn scoped_checkout_reuses_its_header_without_reference_counting() {
    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 4096).unwrap());
    let request = AllocationRequest {
        kind: MemoryKind::Host,
        bytes: 65,
        alignment: 64,
        device: DeviceInstance::HOST_CPU,
    };

    let first = pool.checkout_unique(&request).unwrap();
    let header = first.header_identity();
    assert_eq!(Arc::weak_count(&pool), 1);
    drop(first);
    assert_eq!(Arc::weak_count(&pool), 0);
    assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 128, 0));

    for _ in 0..4 {
        let scoped = pool.checkout_scoped(&request).unwrap();
        assert_eq!(scoped.allocation().header_identity(), header);
        assert_eq!(Arc::weak_count(&pool), 0);
        assert_eq!(Arc::strong_count(&pool), 1);
        assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 0, 65));
        drop(scoped);
        assert_eq!(pool.memory_stats(), MemoryStats::new(128, 128, 128, 0));
    }

    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().escaping_arcs, 0);
    assert_eq!(pool.diagnostics().returns, 5);
    assert_eq!(pool.trim_ready(), 128);
    assert_eq!(pool.memory_stats(), MemoryStats::new(0, 0, 0, 0));
    assert_eq!(pool.diagnostics().header_destroys, 1);
}

#[test]
fn concurrent_and_nested_frames_never_reuse_live_bytes() {
    let plan = plan();
    let pool = Pool::from_policy(MemoryPolicy::bounded(8192, 4096).unwrap());
    let barrier = std::sync::Barrier::new(2);

    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    let frame = RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();
                    let nested = RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();

                    // SAFETY: this thread exclusively writes this bounded region;
                    // it stays live across both barriers and all peer reuse.
                    let (pointer, length) = unsafe { frame.region(0) }.unwrap();

                    // SAFETY: complete initialized canary, retained until the final read.
                    unsafe {
                        pointer.write_bytes(0x73, length);
                    }

                    let first = pointer.addr();
                    // SAFETY: distinct invocation, no payload access.
                    let second = unsafe { nested.region(0) }.unwrap().0.addr();
                    assert_ne!(first, second);

                    barrier.wait();
                    drop(nested);

                    for _ in 0..8 {
                        let churn =
                            RipTrack::acquire(&plan, &pool, DeviceInstance::HOST_CPU).unwrap();

                        // SAFETY: separately owned frame; poison all its bytes before reuse.
                        let (temporary, capacity) = unsafe { churn.region(0) }.unwrap();

                        // SAFETY: unique bounded uninitialized region.
                        unsafe {
                            temporary.write_bytes(0xa9, capacity);
                        }
                    }

                    barrier.wait();
                    // SAFETY: this frame never retired, and initialized bytes cannot
                    // be touched by peer frame returns or nested acquisitions.
                    let initialized = unsafe { std::slice::from_raw_parts(pointer, length) };
                    assert!(initialized.iter().all(|byte| *byte == 0x73));

                    (first, second)
                })
            })
            .collect();

        let addresses: Vec<_> = readers
            .into_iter()
            .map(|reader| reader.join().unwrap())
            .collect();

        assert_ne!(addresses[0].0, addresses[1].0);
        assert_ne!(addresses[0].0, addresses[1].1);
        assert_ne!(addresses[0].1, addresses[1].0);
        assert_ne!(addresses[0].1, addresses[1].1);
    });

    assert_eq!(pool.memory_stats().requested_live_bytes(), 0);
    pool.trim_ready();
    assert_eq!(pool.memory_stats().backing_charge(), 0);
}
