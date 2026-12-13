//! Resident operations and offset readback with native completion accounting.
use std::sync::Arc;

use train_station::cuda::{CudaProbe, CudaProvider};
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
#[allow(
    clippy::print_stdout,
    reason = "the test records the native ownership trace"
)]
fn resident_chain_offset_readback_releases_every_checkout() {
    let probe = CudaProbe::new();
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let provider =
        CudaProvider::try_new_with_probe(0, "resident-offset", Arc::clone(&probe)).unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let runtime = builder.build().unwrap();
    let initial = runtime.memory_stats();
    let (launches, waits) = (probe.launches(), probe.host_waits());

    runtime.enter(|| {
        let host = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let source = host.to_device(&device).unwrap();
        source.eval().unwrap();
        assert_eq!(source.device(), &device);
        assert_eq!(probe.host_waits() - waits, 1, "one admitted upload");

        let first = source.add(&source).unwrap();
        let output = first.mul(&first).unwrap();
        let sibling = output.clone();
        let window = output.narrow(0, 1, 2).unwrap();
        assert_eq!(window.layout().byte_offset(), 4);

        drop((host, source, first, output, sibling));
        let readback = window.to_device(runtime.cpu_device().unwrap()).unwrap();
        assert_eq!(readback.to_vec::<f32>().unwrap(), [16.0, 36.0]);
        assert_eq!(probe.launches() - launches, 2);
        assert_eq!(probe.host_waits() - waits, 4, "upload, two kernels, readback");

        let completed = probe.host_waits();
        window.eval().unwrap();
        readback.eval().unwrap();
        assert_eq!(probe.host_waits(), completed, "observations reuse completion");
        assert!(runtime.memory_stats().requested_live_bytes() > initial.requested_live_bytes());

        println!(
            "native: values=[16,36] offset=4 upload_payload=16 readback_prefix=12 launches={} waits={} live_before_drop={}",
            probe.launches() - launches,
            probe.host_waits() - waits,
            runtime.memory_stats().requested_live_bytes()
        );
    });

    assert_eq!(
        runtime.memory_stats().requested_live_bytes(),
        initial.requested_live_bytes()
    );

    runtime.trim_memory();
    let final_stats = runtime.memory_stats();
    assert_eq!(final_stats.backing_charge(), initial.backing_charge());
    assert_eq!(final_stats.installed_backing(), initial.installed_backing());

    println!(
        "native: outstanding_checkouts=0 final_backing={}",
        final_stats.backing_charge()
    );

    let completed = probe.host_waits();
    drop((runtime, provider));
    assert_eq!(
        probe.host_waits(),
        completed,
        "all submissions already retired"
    );
}
