//! Critical initialized-span and host-allocation contracts.
use std::alloc::Layout as AllocLayout;

use super::Allocation;
use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::runtime::DeviceInstance;

#[test]
fn body_promotion_and_cloned_observers_keep_the_issuing_pool() {
    use crate::memory::{AllocationRequest, MemoryPolicy, MemoryStats, Pool, StorageBody};
    use crate::runtime::MemoryKind;

    let origin = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let foreign = Pool::from_policy(MemoryPolicy::bounded(4096, 0).unwrap());
    let mut allocation = origin
        .checkout_unique(&AllocationRequest {
            bytes: 65,
            alignment: 64,
            device: DeviceInstance::HOST_CPU,
            kind: MemoryKind::Host,
        })
        .unwrap();

    // SAFETY: the unpublished allocation exclusively owns this whole capacity.
    unsafe {
        allocation
            .as_mut_ptr()
            .write_bytes(0x6b, allocation.capacity())
    };

    let mut body = StorageBody::Unique(allocation);
    let first = body.share();
    let second = body.share();
    drop(body);
    drop(first);

    assert_eq!(origin.memory_stats(), MemoryStats::new(128, 128, 0, 65));
    assert_eq!(origin.diagnostics().escaping_arcs, 1);
    assert_eq!(origin.diagnostics().header_destroys, 0);
    assert_eq!(foreign.memory_stats(), MemoryStats::new(0, 0, 0, 0));

    drop(second);
    assert_eq!(origin.memory_stats(), MemoryStats::new(0, 0, 0, 0));
    assert_eq!(origin.diagnostics().header_allocs, 1);
    assert_eq!(origin.diagnostics().header_destroys, 1);
    assert_eq!(foreign.diagnostics().header_allocs, 0);
    assert_eq!(foreign.diagnostics().header_destroys, 0);
}

#[test]
fn allocate_16_align_4() {
    let mut allocation =
        Allocation::allocate_host(16, 4, DeviceInstance::HOST_CPU).expect("16-byte allocation");
    assert_eq!(allocation.capacity(), 16);
    assert!(!allocation.is_empty());
    assert_eq!(allocation.device(), DeviceInstance::HOST_CPU);
    assert_eq!(allocation.as_ptr().addr() % 4, 0);

    let layout = Layout::from_shape(&[4], 4).expect("four packed 4-byte elements");
    allocation
        .bind_layout(&layout, 4)
        .expect("span fits capacity");

    // SAFETY: unique nonempty allocation of 16 bytes.
    unsafe {
        allocation.as_mut_ptr().write(1);
    }

    let lease = allocation.into_lease();
    assert_eq!(lease.capacity(), 16);
    assert_eq!(lease.device(), DeviceInstance::HOST_CPU);
    assert_eq!(lease.allocation().capacity(), 16);
    assert!(!lease.as_ptr().is_null());
}

#[test]
fn zero_size_does_not_allocate() {
    let allocation =
        Allocation::allocate_host(0, 4, DeviceInstance::HOST_CPU).expect("empty allocation");
    assert_eq!(allocation.capacity(), 0);
    assert!(allocation.is_empty());
    let dangling = AllocLayout::from_size_align(0, 4)
        .expect("zero-size layout")
        .dangling_ptr();
    assert_eq!(allocation.as_ptr(), dangling.as_ptr());

    let layout = Layout::from_shape(&[0, 3], 4).expect("empty layout");
    allocation
        .bind_layout(&layout, 4)
        .expect("empty layout needs no buffer");
}

#[test]
fn over_align_64() {
    match Allocation::allocate_host(16, 64, DeviceInstance::HOST_CPU) {
        Ok(allocation) => {
            assert_eq!(allocation.capacity(), 16);
            assert_eq!(allocation.as_ptr().addr() % 64, 0);
        }
        Err(error) => assert_eq!(error.kind(), ErrorKind::Allocation),
    }
}

#[test]
fn binding_checks_encoded_extent_of_signed_strides() {
    let allocation =
        Allocation::allocate_host(7, 4, DeviceInstance::HOST_CPU).expect("padded encoded storage");
    let forward = Layout::from_shape(&[2], 4).expect("packed layout");
    let reversed = Layout::with_offset_strides(&[2], 4, &[-4], 4).expect("reversed packed layout");

    for layout in [&forward, &reversed] {
        allocation.bind_layout(layout, 3).expect("encoded end is 7");
        assert_eq!(
            allocation.bind_layout(layout, 4).unwrap_err().kind(),
            ErrorKind::Layout
        );
    }
}
