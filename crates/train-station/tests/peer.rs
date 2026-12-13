#![cfg(feature = "cuda")]
//! Same-device copy admission and hardware-deferred physical-P2P acceptance.
use train_station::cuda::CudaProvider;
use train_station::memory::AllocationRequest;
use train_station::runtime::MemoryKind;
use train_station::{BuiltinCpuProvider, Runtime};

#[test]
fn same_device_copy_is_admitted_and_host_storage_is_not_a_peer() {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let provider = CudaProvider::try_new(0, "peer-local").unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let runtime = builder.build().unwrap();
    let backend = runtime.catalog().device_backend(device).unwrap();
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    let mut source = backend.allocate(&request).unwrap();
    let mut destination = backend.allocate(&request).unwrap();
    let mut host = backend
        .allocate(&request.with_kind(MemoryKind::PinnedHost))
        .unwrap();
    let cpu = *runtime.cpu_device().unwrap();
    let host_backend = runtime.catalog().device_backend(cpu).unwrap();
    let foreign = host_backend
        .allocate(&AllocationRequest::new(64, 64, cpu))
        .unwrap();

    assert!(backend.supports_peer_copy(&source).unwrap());
    assert!(!backend.supports_peer_copy(&foreign).unwrap());

    // SAFETY: each destination is exclusively owned, the fill initializes all
    // copied bytes, and each completion is joined before its storage is read.
    unsafe {
        backend
            .fill(&mut source, &1.25f32.to_ne_bytes(), 64)
            .unwrap()
            .wait()
            .unwrap();
        backend
            .copy(&mut destination, &source, 64)
            .unwrap()
            .wait()
            .unwrap();
        backend
            .copy(&mut host, &destination, 64)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            std::slice::from_raw_parts(host.address(), 64),
            1.25f32.to_ne_bytes().repeat(16)
        );
    }
}

#[test]
fn peer_and_core_equivalent_staged_copies_preserve_identical_bytes() {
    // Requires two CUDA devices with reported peer access.
    let (Ok(source_provider), Ok(target_provider)) = (
        CudaProvider::try_new(0, "peer-source"),
        CudaProvider::try_new(1, "peer-target"),
    ) else {
        return;
    };
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let source_device = source_provider.install_device(&mut builder).unwrap();
    let target_device = target_provider.install_device(&mut builder).unwrap();
    let runtime = builder.build().unwrap();
    let source_backend = runtime.catalog().device_backend(source_device).unwrap();
    let target_backend = runtime.catalog().device_backend(target_device).unwrap();
    let request = |device, kind| AllocationRequest::new(64, 64, device).with_kind(kind);
    let mut source = source_backend
        .allocate(&request(source_device, MemoryKind::Device))
        .unwrap();

    if !target_backend.supports_peer_copy(&source).unwrap() {
        return;
    }

    // SAFETY: every destination is exclusively owned, all source bytes were
    // initialized by the prior joined fill/copy, and every outcome is joined.
    unsafe {
        source_backend
            .fill(&mut source, &1.25f32.to_ne_bytes(), 64)
            .unwrap()
            .wait()
            .unwrap();
        let mut direct = target_backend
            .allocate(&request(target_device, MemoryKind::Device))
            .unwrap();
        target_backend
            .copy(&mut direct, &source, 64)
            .unwrap()
            .wait()
            .unwrap();
        let mut staging = source_backend
            .allocate(&request(source_device, MemoryKind::PinnedHost))
            .unwrap();
        source_backend
            .copy(&mut staging, &source, 64)
            .unwrap()
            .wait()
            .unwrap();
        let mut staged = target_backend
            .allocate(&request(target_device, MemoryKind::Device))
            .unwrap();
        target_backend
            .copy(&mut staged, &staging, 64)
            .unwrap()
            .wait()
            .unwrap();
        let mut direct_host = target_backend
            .allocate(&request(target_device, MemoryKind::PinnedHost))
            .unwrap();
        let mut staged_host = target_backend
            .allocate(&request(target_device, MemoryKind::PinnedHost))
            .unwrap();
        target_backend
            .copy(&mut direct_host, &direct, 64)
            .unwrap()
            .wait()
            .unwrap();
        target_backend
            .copy(&mut staged_host, &staged, 64)
            .unwrap()
            .wait()
            .unwrap();

        let direct_bytes = std::slice::from_raw_parts(direct_host.address(), 64);
        let staged_bytes = std::slice::from_raw_parts(staged_host.address(), 64);
        assert_eq!(direct_bytes, staged_bytes);
        assert_eq!(direct_bytes, 1.25f32.to_ne_bytes().repeat(16));
    }
}
