//! Exact admission, permanent refusal and recoverable prelaunch pressure.

use std::sync::Barrier;
use std::thread;

use crate::memory::packed::PackedKey;
use crate::memory::pool::Pool;
use crate::memory::pool::tests::support::{allocation_error, request};
use crate::memory::{AllocationPlacement, MemoryPolicy, RetentionMode};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorSpec};

fn fixed_policy(backing: usize) -> MemoryPolicy {
    MemoryPolicy::bounded(backing, backing)
        .unwrap()
        .with_retention(RetentionMode::Fixed)
}

#[test]
fn exact_fit_precedes_destructive_eviction() {
    let payload = request(1025 * size_of::<f32>(), 64);

    for cap in [4160, 4159] {
        let pool = Pool::from_policy(MemoryPolicy::bounded(cap, 0).unwrap());
        assert_eq!(pool.checkout_charge(&payload).unwrap(), 4160);
        let result = pool.checkout(&payload);

        if cap == 4160 {
            let allocation = result.unwrap();
            assert_eq!(allocation.capacity(), 4100);
            assert_eq!(allocation.charge(), 4160);
            assert_eq!(allocation.as_ptr().addr() % 64, 0);
            assert_eq!(pool.memory_stats().requested_live_bytes(), 4100);
            drop(allocation);
        } else {
            let error = allocation_error(result);
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert!(!Pool::can_retry_allocation(&error));
            assert_eq!(pool.upstream_count(), 0);
        }

        assert_eq!(pool.memory_stats().backing_charge(), 0);
        assert_eq!(pool.memory_stats().installed_backing(), 0);
    }

    let pool = Pool::from_policy(fixed_policy(4159));
    let unrelated = request(64, 64);
    let block = pool.checkout(&unrelated).unwrap();
    let address = block.as_ptr();
    drop(block);

    let before = pool.memory_stats();
    let error = allocation_error(pool.checkout(&payload));
    assert!(!Pool::can_retry_allocation(&error));
    assert_eq!(pool.memory_stats(), before);
    assert_eq!(pool.diagnostics().evictions, 0);
    assert_eq!(pool.checkout(&unrelated).unwrap().as_ptr(), address);

    pool.set_policy(fixed_policy(4160));
    let exact = pool.checkout(&payload).unwrap();
    assert_eq!(exact.charge(), 4160);
    assert_eq!(pool.diagnostics().evictions, 1);
    assert_eq!(pool.memory_stats().cached_charge(), 0);
    drop(exact);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
}

#[test]
fn exact_fit_precedes_destructive_eviction_preserves_warm_hits_and_rolls_back_failure() {
    let payload = request(4100, 64);
    let pool = Pool::from_policy(fixed_policy(8192));
    let block = pool.checkout(&payload).unwrap();
    assert_eq!(block.capacity(), 5120);
    let address = block.as_ptr();
    drop(block);

    let warm = pool.checkout(&payload).unwrap();
    assert_eq!(warm.as_ptr(), address);
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.upstream_count(), 1);
    drop(warm);

    pool.set_policy(fixed_policy(4160));
    pool.arm_alloc_failure();
    let error = allocation_error(pool.checkout(&payload));
    assert_eq!(error.message(), "injected allocation failure");
    assert!(Pool::can_retry_allocation(&error));
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert_eq!(pool.upstream_count(), 1);

    let exact = pool.checkout(&payload).unwrap();
    assert_eq!(exact.charge(), 4160);
    assert_eq!(pool.upstream_count(), 2);
    drop(exact);

    pool.set_policy(fixed_policy(4159));
    assert!(pool.checkout(&payload).is_err());
    pool.set_policy(fixed_policy(8192));
    let class = pool.checkout(&payload).unwrap();
    assert_eq!(class.charge(), 5120);
}

#[test]
fn exact_fit_precedes_destructive_eviction_during_policy_replacement() {
    let high = fixed_policy(8192);
    let low = fixed_policy(4159);
    let pool = Pool::from_policy(high);
    let start = Barrier::new(2);

    thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..128 {
                pool.set_policy(low);
                pool.set_policy(high);
            }
        });
        start.wait();
        for _ in 0..256 {
            match pool.checkout(&request(4100, 64)) {
                Ok(allocation) => {
                    assert!([4160, 5120].contains(&allocation.charge()));
                    assert_eq!(allocation.as_ptr().addr() % 64, 0);
                }
                Err(error) => assert_eq!(error.kind(), ErrorKind::Allocation),
            }
        }
    });

    pool.set_policy(low);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert!(!Pool::can_retry_allocation(&allocation_error(
        pool.checkout(&request(4100, 64))
    )));
    pool.set_policy(fixed_policy(4160));
    assert_eq!(pool.checkout(&request(4100, 64)).unwrap().charge(), 4160);
}

#[test]
fn exact_fit_precedes_destructive_eviction_keeps_retained_packs_on_permanent_refusal() {
    let runtime = Runtime::builder()
        .memory_policy(fixed_policy(4159))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let source = Tensor::scalar(1.0f32).unwrap();
        let spec = TensorSpec::new(
            source.dtype().identity(),
            source.layout().clone(),
            source.device().identity(),
        );
        let key = PackedKey {
            source: spec.clone(),
            packed: spec,
            format: b"exact-fit-test/v1",
            numerics: runtime.numerics(),
            target: runtime.cpu_features(),
            epoch: runtime.cpu_hardware().epoch(),
            placement: AllocationPlacement::default(),
        };

        let mut pack_request = request(64, 64);
        pack_request.device = *runtime.cpu_device().unwrap();
        let mut pack = runtime.pool().checkout(&pack_request).unwrap();

        // SAFETY: the complete exclusive pack is initialized before publication.
        unsafe { pack.as_mut_ptr().write_bytes(0x39, 64) };

        runtime
            .packed_cache()
            .borrow_mut()
            .insert(source.value(), (key.clone(), pack.into_lease()));

        let unrelated = runtime.pool().checkout(&pack_request).unwrap();
        let address = unrelated.as_ptr();
        drop(unrelated);

        let before = runtime.memory_stats();
        let packs = runtime.packed_cache_stats();
        assert_eq!(packs.entries, 1);

        let mut payload = request(4100, 64);
        payload.device = pack_request.device;
        let mut attempts = 0;
        let error = allocation_error(runtime.retry_storage(|| {
            attempts += 1;
            runtime.pool().checkout(&payload)
        }));
        assert_eq!(attempts, 1);
        assert!(!runtime.reclaim_optional(&error));
        assert_eq!(runtime.memory_stats(), before);
        assert_eq!(runtime.packed_cache_stats(), packs);

        let public_error = Tensor::full(&[1025], 2.0).err().unwrap();
        assert_eq!(public_error.kind(), ErrorKind::Allocation);
        assert_eq!(runtime.memory_stats(), before);
        assert_eq!(runtime.packed_cache_stats(), packs);
        assert_eq!(
            runtime.pool().checkout(&pack_request).unwrap().as_ptr(),
            address
        );

        let reader = runtime
            .packed_cache()
            .borrow_mut()
            .get(source.value(), &key)
            .unwrap();

        // SAFETY: retained reader owns this initialized immutable pack.
        assert_eq!(unsafe { *reader.span().0.add(63) }, 0x39);
        drop(reader);

        let probe = runtime.check_optional_scratch(8192).unwrap_err();
        assert!(Pool::can_retry_allocation(&probe));
        let mut attempts = 0;
        runtime.pool().arm_alloc_failure();
        let allocation = runtime
            .retry_storage(|| {
                attempts += 1;
                runtime.pool().checkout(&request(256, 64))
            })
            .unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(runtime.packed_cache_stats().entries, 0);
        assert_eq!(runtime.packed_cache_stats().pressure_retries, 1);
        drop(allocation);
    });
}

#[test]
fn exact_fit_precedes_destructive_eviction_at_the_public_tensor_boundary() {
    for cap in [4160, 4159] {
        let runtime = Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            let result = Tensor::full(&[1025], 2.0);

            if cap == 4160 {
                let tensor = result.unwrap();
                assert_eq!(tensor.to_vec::<f32>().unwrap(), vec![2.0; 1025]);
                assert_eq!(runtime.memory_stats().backing_charge(), cap);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 4100);
                drop(tensor);
            } else {
                assert_eq!(result.err().unwrap().kind(), ErrorKind::Allocation);
                assert_eq!(runtime.memory_diagnostics().upstream, 0);
            }

            assert_eq!(runtime.memory_stats().backing_charge(), 0);
            assert_eq!(runtime.packed_cache_stats().pressure_retries, 0);
        });
    }
}

#[cfg(all(
    target_pointer_width = "64",
    target_abi = "",
    any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos",
        target_os = "windows"
    )
))]
#[test]
fn exact_fit_precedes_destructive_eviction_uses_selected_vm_charge() {
    use crate::memory::headers::host_layout;
    use crate::memory::vm::{FAIL_MAPPING, HostAllocator, HostAllocatorKind};

    for (threshold, bytes) in [(0, 4100), (0, (1 << 20) + 4), (5000, 4100)] {
        let allocator = HostAllocator::new(HostAllocatorKind::VirtualMemory {
            min_bytes: threshold,
        })
        .unwrap();

        let layout = host_layout(bytes, 64).unwrap();
        let charge = allocator
            .mapping_bytes(layout)
            .unwrap()
            .unwrap_or(layout.size());

        let pool = Pool::from_allocator(MemoryPolicy::bounded(charge, 0).unwrap(), allocator);
        let payload = request(bytes, 64);
        assert_eq!(pool.checkout_charge(&payload).unwrap(), charge);
        let allocation = pool.checkout(&payload).unwrap();
        assert_eq!(allocation.charge(), charge);
        assert_eq!(allocation.as_ptr().addr() % 64, 0);
        drop(allocation);
        assert_eq!(pool.memory_stats().backing_charge(), 0);

        pool.set_policy(MemoryPolicy::bounded(charge - 1, 0).unwrap());
        assert!(!Pool::can_retry_allocation(&allocation_error(
            pool.checkout(&payload)
        )));
        assert_eq!(pool.memory_stats().backing_charge(), 0);

        if threshold == 0 {
            pool.set_policy(MemoryPolicy::bounded(charge, 0).unwrap());
            FAIL_MAPPING.with(|failure| failure.set(true));
            let error = allocation_error(pool.checkout(&payload));
            assert_eq!(
                error.message(),
                "injected virtual-memory acquisition failure"
            );
            assert!(Pool::can_retry_allocation(&error));
            assert_eq!(pool.memory_stats().backing_charge(), 0);
        }
    }
}
