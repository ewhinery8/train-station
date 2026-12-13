//! Critical snapshot, budget and joined-reader retention contracts.
use super::super::packed::*;
use super::super::{AllocationRequest, Pool};
use crate::memory::MemoryPolicy;
use crate::operation::TensorSpec;
use crate::{BuiltinCpuProvider, Runtime, Tensor};

fn runtime() -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn key(value: &Tensor) -> PackedKey {
    let spec = TensorSpec::new(
        value.dtype().identity(),
        value.layout().clone(),
        value.device().identity(),
    );
    PackedKey {
        source: spec.clone(),
        packed: spec,
        format: b"test/v1",
        numerics: crate::operation::Numerics::STRICT,
        target: crate::runtime::CpuFeatures::none(),
        epoch: 0,
        placement: AllocationPlacement::default(),
    }
}

fn lease(pool: &std::sync::Arc<Pool>, bytes: usize) -> super::super::StorageLease {
    let mut allocation = pool
        .checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes,
            alignment: 64,
            device: crate::DeviceInstance::HOST_CPU,
        })
        .unwrap();

    // SAFETY: exclusively owned whole block; initialize exactly the requested span.
    unsafe {
        allocation.as_mut_ptr().write_bytes(0x39, bytes);
    }

    assert_eq!(allocation.placement().observed, NumaLocation::Unknown);
    allocation.into_lease()
}

#[test]
fn ready_reuse_prefers_local_hints_without_relabeling_residency() {
    let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 4096).unwrap());
    let request = AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: 64,
        alignment: 64,
        device: crate::DeviceInstance::HOST_CPU,
    };

    let first = pool
        .checkout_preferred(&request, NumaLocation::Node(1))
        .unwrap();
    let second = pool
        .checkout_preferred(&request, NumaLocation::Node(2))
        .unwrap();

    let pointers = (first.as_ptr(), second.as_ptr());
    drop((first, second));

    for (node, pointer) in [(2, pointers.1), (1, pointers.0)] {
        let held = pool
            .checkout_preferred(&request, NumaLocation::Node(node))
            .unwrap();
        assert_eq!(held.as_ptr(), pointer);
        assert_eq!(
            held.placement(),
            AllocationPlacement {
                preferred: NumaLocation::Node(node),
                observed: NumaLocation::Unknown
            }
        );
        drop(held);
    }

    let held = pool
        .checkout_preferred(&request, NumaLocation::Node(3))
        .unwrap();
    assert_ne!(held.placement().preferred, NumaLocation::Node(3));
    assert_eq!(held.placement().observed, NumaLocation::Unknown);

    assert_eq!(
        AllocationPlacement {
            preferred: NumaLocation::Unknown,
            observed: NumaLocation::Node(1)
        }
        .access_cost(NumaLocation::Node(2)),
        3
    );
    assert_eq!(
        AllocationPlacement::default().access_cost(NumaLocation::Node(2)),
        2
    );
}

#[test]
fn ranked_take_preserves_preference_and_every_block() {
    // The only Node(2) hint is behind eleven other compatible ready blocks.
    // Reuse must preserve preference, provenance and every uniquely owned block.
    let pool = Pool::from_policy(MemoryPolicy::bounded(1 << 20, 1 << 20).unwrap());
    let request = AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes: 64,
        alignment: 64,
        device: crate::DeviceInstance::HOST_CPU,
    };

    let held: Vec<_> = (0..12)
        .map(|index| {
            let preferred = if index == 11 { 2 } else { 1 };
            pool.checkout_preferred(&request, NumaLocation::Node(preferred))
                .unwrap()
        })
        .collect();

    let mut pointers: Vec<_> = held.iter().map(|block| block.as_ptr() as usize).collect();
    let preferred_pointer = pointers[11];
    pointers.sort_unstable();
    drop(held);
    let cached = pool.cached_bytes();

    let mut taken = Vec::new();
    for index in 0..12 {
        let block = pool
            .checkout_preferred(&request, NumaLocation::Node(2))
            .unwrap();
        let placement = block.placement();
        assert_eq!(placement.observed, NumaLocation::Unknown);
        assert!(matches!(placement.preferred, NumaLocation::Node(1 | 2)));
        if index == 0 {
            assert_eq!(block.as_ptr() as usize, preferred_pointer);
        }
        taken.push(block);
    }

    let mut reused: Vec<_> = taken.iter().map(|block| block.as_ptr() as usize).collect();
    reused.sort_unstable();
    assert_eq!(reused, pointers);
    assert_eq!(pool.cached_bytes(), 0);
    drop(taken);
    assert_eq!(pool.cached_bytes(), cached);
}

#[test]
fn snapshot_identity_format_mapping_epoch_and_host_mutation_miss() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut tensor = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let old = std::rc::Rc::downgrade(tensor.value());
        let original = key(&tensor);
        let mut cache = PackedCache::new((4, 4096));
        cache.insert(
            tensor.value(),
            (original.clone(), lease(runtime.pool(), 64)),
        );
        assert!(cache.get(tensor.value(), &original).is_some());

        for change in 0..7 {
            let mut changed = original.clone();
            match change {
                0 => changed.format = b"test/v2",
                1 => changed.epoch += 1,
                2 => changed.source.layout = changed.source.layout.transpose(0, 1).unwrap(),
                3 => changed.packed.layout = changed.packed.layout.transpose(0, 1).unwrap(),
                4 => changed.placement.preferred = NumaLocation::Node(1),
                5 => changed.target = crate::runtime::CpuFeatures::detect(),
                _ => changed.numerics = changed.numerics.allow_reassociation(),
            }

            if changed != original {
                assert!(cache.get(tensor.value(), &changed).is_none());
            }
        }

        let _guard = crate::no_grad();
        tensor
            .host_write::<f32, _>(|values| values[0] = 9.0)
            .unwrap();

        assert!(!old.ptr_eq(&std::rc::Rc::downgrade(tensor.value())));
        assert!(cache.get(tensor.value(), &original).is_none());

        drop(tensor);
        assert!(
            old.upgrade().is_none(),
            "retention must not keep the value graph alive"
        );

        // Weak identity holds the old Rc allocation, so shell and allocator address
        // reuse cannot make a new live value match the expired snapshot.
        let replacement = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert!(cache.get(replacement.value(), &original).is_none());
    });
}

#[test]
fn eviction_keeps_concurrent_readers_and_disjoint_accounting() {
    let runtime = runtime();
    runtime.enter(|| {
        let tensor = Tensor::scalar(1.0f32).unwrap();
        let pool = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
        let mut cache = PackedCache::new((1, 128));
        let original = key(&tensor);
        cache.insert(tensor.value(), (original.clone(), lease(&pool, 65)));

        let charge = pool.memory_stats().backing_charge();
        assert_eq!(cache.stats().idle_bytes, charge);

        let reader = cache.get(tensor.value(), &original).unwrap();
        assert_eq!(cache.stats().idle_bytes, 0);
        assert_eq!(cache.stats().borrowed_bytes, charge);

        let peer = reader.clone();
        let ready = std::sync::Barrier::new(2);
        let released = std::sync::Barrier::new(2);

        std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                released.wait();
                // SAFETY: cloned lease remains initialized and live past eviction.
                let bytes = unsafe { std::slice::from_raw_parts(peer.span().0, 65) };
                assert!(bytes.iter().all(|byte| *byte == 0x39));
            });

            ready.wait();
            cache.clear();
            assert_eq!(cache.stats().entries, 0);
            assert_eq!(cache.stats().borrowed_bytes, charge);
            assert_eq!(pool.memory_stats().backing_charge(), charge);
            released.wait();
        });

        drop(peer);
        drop(reader);
        assert_eq!(cache.stats().borrowed_bytes, 0);
        assert_eq!(pool.memory_stats().backing_charge(), 0);

        let mut disabled = PackedCache::new((0, 128));
        disabled.insert(tensor.value(), (original, lease(&pool, 64)));
        assert_eq!(disabled.stats().cache_bytes, 0);
        assert_eq!(pool.memory_stats().backing_charge(), 0);
    });
}

#[test]
fn obsolete_packs_yield_under_64mib_cap_but_active_pack_stays_valid() {
    const MIB: usize = 1024 * 1024;

    for active in [false, true] {
        let runtime = Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(64 * MIB, 32 * MIB).unwrap())
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let input = Tensor::ones(&[4 * MIB]).unwrap();
            input.eval().unwrap();
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 16 * MIB);

            let original = key(&input);
            runtime.packed_cache().borrow_mut().insert(
                input.value(),
                (original.clone(), lease(runtime.pool(), 32 * MIB)),
            );

            let reader = active.then(|| {
                runtime
                    .packed_cache()
                    .borrow_mut()
                    .get(input.value(), &original)
                    .unwrap()
            });

            let output = input.expand(&[2, 4 * MIB]).unwrap().square().unwrap();
            let result = output.eval();

            assert_eq!(result.is_ok(), !active);
            assert_eq!(runtime.packed_cache_stats().pressure_retries, 1);

            if let Some(reader) = &reader {
                // SAFETY: evicted immutable data remains live through this borrow.
                assert_eq!(unsafe { *reader.span().0.add(32 * MIB - 1) }, 0x39);
            } else {
                let values = output.host_read::<f32>().unwrap();
                assert_eq!(values.as_ref()[0], 1.0);
                assert_eq!(values.as_ref()[8 * MIB - 1], 1.0);
            }

            assert!(runtime.memory_stats().backing_charge() <= 64 * MIB);

            drop((output, reader, input));
            runtime.trim_memory();
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
        });
    }
}

#[test]
fn cached_copy_invalidation_preserves_no_allocation_host_write_and_old_reader() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut tensor = Tensor::scalar(1.0f32).unwrap();
        let original = key(&tensor);
        let identity = std::rc::Rc::as_ptr(tensor.value());

        runtime.packed_cache().borrow_mut().insert(
            tensor.value(),
            (original.clone(), lease(runtime.pool(), 64)),
        );

        let reader = runtime
            .packed_cache()
            .borrow_mut()
            .get(tensor.value(), &original)
            .unwrap();

        let _guard = crate::no_grad();
        tensor
            .try_write::<f32, _>(|values| values[0] = 3.0)
            .unwrap();

        assert_eq!(std::rc::Rc::as_ptr(tensor.value()), identity);
        assert_eq!(tensor.to_vec::<f32>().unwrap(), vec![3.0]);
        assert!(
            runtime
                .packed_cache()
                .borrow_mut()
                .get(tensor.value(), &original)
                .is_none()
        );

        // SAFETY: the initialized independent packed lease survives invalidation.
        assert_eq!(unsafe { *reader.span().0 }, 0x39);
        assert_eq!(runtime.packed_cache_stats().borrowed_bytes, 64);

        drop(reader);
        assert_eq!(runtime.packed_cache_stats().borrowed_bytes, 0);
    });
}
