#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
pub(super) mod configuration;

use std::sync::Arc;

use crate::cuda::{Artifact, CudaFusedProvider, CudaProbe, CudaProvider, FusedOptions, FusedProbe};
use crate::plan::{Executable, Fusion};
use crate::runtime::{DeviceIdentity, Provider};
use crate::{DeviceInstance, ErrorKind, Runtime, RuntimeBuilder, TensorError};

#[test]
fn unsupported_target_reports_device_error() {
    let error = CudaProvider::try_new(0, format!("enumerated-gpu-{}", 0)).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert_eq!(error.message(), crate::cuda::unsupported().message());

    let probe = CudaProbe::new();
    let observed = CudaProvider::try_new_with_probe(0, "test", Arc::clone(&probe)).unwrap_err();

    assert_eq!(observed.kind(), error.kind());
    assert_eq!(observed.message(), error.message());
    assert_eq!((probe.launches(), probe.host_waits()), (0, 0));
    assert_eq!(error.message(), "CUDA companion supports Linux 64-bit only");
}

#[test]
fn portable_provider_surface_has_the_native_signatures() {
    // Construction always fails here, so check the unreachable instance methods by type.
    let _: fn(&CudaProvider) -> DeviceIdentity = CudaProvider::identity;
    let _: fn(&CudaProvider) -> &str = CudaProvider::label;
    let _: fn(&CudaProvider) -> crate::runtime::ProviderIdentity = CudaProvider::provider_identity;
    let _: fn(&CudaFusedProvider) -> crate::runtime::ProviderIdentity =
        CudaFusedProvider::provider_identity;
    let _: fn(&CudaProvider, &mut RuntimeBuilder) -> Result<DeviceInstance, TensorError> =
        CudaProvider::install_device;
    let _: fn(&CudaProvider) -> Result<CudaFusedProvider, TensorError> = CudaFusedProvider::try_new;
    let _: fn(CudaFusedProvider, FusedOptions) -> Result<CudaFusedProvider, TensorError> =
        CudaFusedProvider::options;
    let _: fn(CudaFusedProvider, Arc<FusedProbe>) -> CudaFusedProvider =
        CudaFusedProvider::with_probe;
    let _: fn(CudaFusedProvider, Artifact) -> CudaFusedProvider = CudaFusedProvider::with_artifact;
    let _: fn(&CudaFusedProvider, &Runtime, usize) -> Result<Fusion, TensorError> =
        CudaFusedProvider::definition;
    let _: fn(&CudaFusedProvider, &Runtime, usize) -> Result<Arc<Executable>, TensorError> =
        CudaFusedProvider::compile;
    let _: fn(&CudaFusedProvider, &mut RuntimeBuilder) -> Result<(), TensorError> =
        <CudaFusedProvider as Provider>::install;
}

#[test]
fn portable_probe_reports_no_native_work() {
    let probe = FusedProbe::new();

    assert_eq!(probe.requests(), 0);
    assert_eq!(probe.declined(), 0);
    assert_eq!(probe.failed(), 0);
    assert_eq!(probe.generated(), 0);
    assert_eq!(probe.emitted(), 0);
    assert_eq!(probe.artifact_modules(), 0);
    assert_eq!(probe.artifact_mismatches(), 0);
    assert_eq!(probe.modules_loaded(), 0);
    assert_eq!(probe.modules_live(), 0);
    assert_eq!(probe.launches(), 0);
    assert_eq!(probe.graph_launches(), 0);
    assert_eq!(probe.graph_rebinds(), 0);
    assert_eq!(probe.graph_builds(), 0);
    assert_eq!(probe.graph_fallbacks(), 0);
    assert_eq!(probe.graph_busy_ordinary(), 0);
    assert_eq!(probe.graph_instances_live(), 0);
    assert_eq!(probe.graph_bytes(), 0);
    assert_eq!(probe.selected_width(), 0);
    assert_eq!(probe.selected_block(), 0);
    for ordinal in [0, 1, usize::MAX] {
        assert_eq!(probe.schedule_launches(ordinal), 0);
    }
    assert_eq!(probe.schedules_pruned(), 0);
    assert_eq!(probe.timed_flights(), 0);
    assert_eq!(probe.timed(), 0);
    assert_eq!(probe.timing_errors(), 0);
    assert_eq!(probe.gpu_nanos(), 0);
    assert_eq!(probe.last_gpu_nanos(), 0);
    for width in [0, 1, 2, 3, 4, 8, u32::MAX] {
        assert_eq!(probe.registers(width), 0);
    }
    assert_eq!(probe.max_local_bytes(), 0);
    assert_eq!(probe.max_shared_bytes(), 0);
    assert_eq!(probe.entries_inspected(), 0);
    assert_eq!(probe.first_error(), None);
}
