//! Original-provider, full-extent accounting and independent-owner gates.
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
pub(super) mod release_tests;

use super::{HostAllocator, HostAllocatorKind};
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
use crate::memory::{AllocationRequest, MemoryPolicy, Pool};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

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
fn pool(threshold: usize, limit: usize) -> std::sync::Arc<Pool> {
    Pool::from_allocator(
        MemoryPolicy::bounded(limit, limit).unwrap(),
        HostAllocator::new(HostAllocatorKind::VirtualMemory {
            min_bytes: threshold,
        })
        .unwrap(),
    )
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
fn request(bytes: usize, alignment: usize) -> AllocationRequest {
    AllocationRequest {
        kind: crate::runtime::MemoryKind::Host,
        bytes,
        alignment,
        device: crate::DeviceInstance::HOST_CPU,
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
fn vm_full_extent_alignment_threshold_and_empty() {
    let provider =
        HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 2 << 20 }).unwrap();
    let page = provider.page;
    let pool = pool(2 << 20, 32 << 20);
    assert_eq!(pool.host_allocator(), provider.kind());

    for bytes in [0, (2 << 20) - 1, 2 << 20, (2 << 20) + 1] {
        for alignment in [1, 64, provider.granularity * 4] {
            let request = request(bytes, alignment);
            let charge = pool.checkout_charge(&request).unwrap();
            let ordinary = pool.checkout(&request).unwrap();
            assert_eq!(ordinary.charge(), charge);
            drop(ordinary);

            let mut allocation = pool.checkout_unique_exact(&request).unwrap();
            let layout = crate::memory::headers::host_layout(bytes, alignment).unwrap();
            let expected = if bytes == 0 {
                0
            } else {
                provider
                    .mapping_bytes(layout)
                    .unwrap()
                    .unwrap_or(layout.size())
            };

            assert_eq!(allocation.charge(), expected);

            if bytes != 0 {
                assert_eq!(allocation.as_ptr().addr() % alignment, 0);

                // SAFETY: exclusive nonempty allocation of exactly the requested byte count.
                unsafe {
                    allocation.as_mut_ptr().write_bytes(0xa7, bytes);
                }

                // SAFETY: the complete requested buffer was initialized above.
                let initialized = unsafe { std::slice::from_raw_parts(allocation.as_ptr(), bytes) };
                assert!(initialized.iter().all(|byte| *byte == 0xa7));
            }

            if bytes >= 2 << 20 {
                assert_eq!(allocation.charge() % page, 0);
            }

            drop(allocation);
        }
    }

    pool.trim_ready();
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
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
fn vm_reservation_map_failure_overflow_and_reuse() {
    let provider = HostAllocator::new(HostAllocatorKind::VirtualMemory { min_bytes: 1 }).unwrap();
    let bytes = 2 << 20;
    let alignment = provider.granularity * 4;
    let layout = crate::memory::headers::host_layout(bytes, alignment).unwrap();
    let charge = provider.mapping_bytes(layout).unwrap().unwrap();
    let bounded = pool(1, charge - 1);

    assert!(
        bounded
            .checkout_unique_exact(&request(bytes, alignment))
            .is_err()
    );
    assert_eq!(bounded.memory_stats().backing_charge(), 0);

    let pool = pool(1, 32 << 20);
    super::FAIL_MAPPING.with(|failure| failure.set(true));

    assert_eq!(
        pool.checkout(&request(bytes, 64)).err().unwrap().kind(),
        ErrorKind::Allocation
    );
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert!(pool.checkout(&request(usize::MAX, 64)).is_err());
    assert!(pool.checkout(&request(bytes, 3)).is_err());
    assert_eq!(pool.memory_stats().backing_charge(), 0);

    let allocation = pool.checkout(&request(bytes, 64)).unwrap();
    let pointer = allocation.as_ptr();
    let original_charge = allocation.charge();
    drop(allocation);

    let allocation = pool.checkout(&request(bytes, 64)).unwrap();
    assert_eq!(allocation.as_ptr(), pointer);
    assert_eq!(allocation.charge(), original_charge);
    drop(allocation);

    pool.trim_ready();
    assert_eq!(pool.memory_stats().backing_charge(), 0);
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
fn vm_origin_survives_pool_and_cross_thread_last_lease() {
    let pool = pool(1, 32 << 20);
    let mut allocation = pool.checkout(&request(2 << 20, 64)).unwrap();

    // SAFETY: unique live allocation with at least one initialized byte.
    unsafe {
        allocation.as_mut_ptr().write(0x7b);
    }

    let lease = allocation.into_lease();
    let weak = std::sync::Arc::downgrade(&pool);
    drop(pool);
    assert!(weak.upgrade().is_none());

    std::thread::spawn(move || {
        // SAFETY: original mapping survives its pool and remains owned by this lease.
        assert_eq!(unsafe { lease.as_ptr().read() }, 0x7b);
        drop(lease);
    })
    .join()
    .unwrap();
}

#[test]
fn vm_public_builder_and_global_default() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(runtime.pool().host_allocator(), HostAllocatorKind::Global);

    runtime.enter(|| {
        let input = Tensor::from_iter([1.0f32, 2.0], &[2]).unwrap();
        assert_eq!(
            input.add(&input).unwrap().to_vec::<f32>().unwrap(),
            [2.0, 4.0]
        );
    });

    for min_bytes in [0, 1, usize::MAX] {
        let kind = HostAllocatorKind::VirtualMemory { min_bytes };
        let result = Runtime::builder()
            .host_allocator(kind)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build();

        if cfg!(all(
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
        )) {
            assert_eq!(result.unwrap().pool().host_allocator(), kind);
        } else {
            let error = result.err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert!(error.to_string().contains("unsupported on this target ABI"));
        }
    }
}

#[test]
fn vm_windows_geometry_and_overflow_planning() {
    let provider = HostAllocator {
        kind: HostAllocatorKind::VirtualMemory { min_bytes: 1 },
        page: 4096,
        granularity: 65536,
    };

    let layout = std::alloc::Layout::from_size_align(2 << 20, 131072).unwrap();
    assert_eq!(
        provider.mapping_bytes(layout).unwrap(),
        Some((2 << 20) + 65536)
    );

    let overflowing = std::alloc::Layout::from_size_align(isize::MAX as usize, 1).unwrap();
    assert!(provider.mapping_bytes(overflowing).is_err());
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
fn vm_os_rejects_impossible_extent() {
    let error = super::Mapping::allocate(usize::MAX).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Allocation);
    let message = error.message();

    let operation = if cfg!(target_os = "windows") {
        "VirtualAlloc reserve/commit"
    } else {
        "mmap"
    };

    let code = message
        .strip_prefix(&format!("{operation} failed with OS code "))
        .unwrap()
        .strip_suffix(&format!(" for {} bytes", usize::MAX))
        .unwrap()
        .parse::<i64>()
        .unwrap();
    assert_ne!(code, 0);
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
#[test]
fn vm_protection_failure_preserves_native_code_and_extent() {
    let page = super::Mapping::page_size().unwrap();
    let mapping = super::Mapping::allocate(page).unwrap();

    // mprotect must reject a non-page-aligned address with EINVAL (22), without
    // changing the owned mapping's permissions or its original release extent.
    let interior = std::ptr::NonNull::new(mapping.base().as_ptr().wrapping_add(1)).unwrap();
    let error = super::platform::protect_executable(interior, page - 1).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Allocation);
    assert_eq!(
        error.message(),
        format!(
            "mprotect to read/execute failed with OS code 22 for {} bytes",
            page - 1
        )
    );
}
