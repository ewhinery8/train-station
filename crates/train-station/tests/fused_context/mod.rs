//! Native-context provenance at fused installation and invocation.
use std::sync::Arc;

use train_station::cuda::{CudaFusedProvider, CudaProvider, FusedProbe};
use train_station::runtime::{CpuExecutionOptions, CpuThreading, Provider};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

use crate::fused_support::{HEADLINE, bits, chain, columns, expected, on, served, single};

fn install_and_compute(
    installed: &CudaProvider,
    compatible: &CudaProvider,
    incompatible: &CudaProvider,
) -> Runtime {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let device = installed.install_device(&mut builder).unwrap();
    let refused_probe = FusedProbe::new();
    let refused = CudaFusedProvider::try_new(incompatible)
        .unwrap()
        .with_probe(Arc::clone(&refused_probe));
    // All base contexts already exist; only additional fused work is counted here.
    let before = (
        refused_probe.requests(),
        refused_probe.modules_loaded(),
        refused_probe.launches(),
    );
    let error = refused.install(&mut builder).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(error.message().contains("native context"), "{error}");
    assert_eq!(
        (
            refused_probe.requests(),
            refused_probe.modules_loaded(),
            refused_probe.launches(),
        ),
        before,
        "refused installation must not request, load or launch generated code"
    );

    // Reuse the same builder: rejection must precede generator registration.
    let probe = FusedProbe::new();
    let fused = CudaFusedProvider::try_new(compatible)
        .unwrap()
        .options(single())
        .unwrap()
        .with_probe(Arc::clone(&probe));
    fused.install(&mut builder).unwrap();
    assert_eq!((probe.modules_loaded(), probe.launches()), (0, 0));

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let compiled = runtime
            .compile(
                &chain(&runtime, device.identity(), (1, HEADLINE)),
                served(1),
            )
            .unwrap();
        assert_eq!((probe.generated(), probe.modules_loaded()), (1, 1));

        let columns = columns(3, 37, 5);
        let inputs: Vec<Tensor> = columns.iter().map(|column| on(&device, column)).collect();
        let output = compiled
            .apply(&[&inputs[0], &inputs[1], &inputs[2]])
            .unwrap();
        let reference: Vec<u32> = (0..37)
            .map(|row| {
                expected(
                    HEADLINE,
                    &[columns[0][row], columns[1][row], columns[2][row]],
                )
            })
            .collect();

        assert_eq!(bits(&output[0], &runtime), reference);
        assert_eq!((probe.modules_loaded(), probe.launches()), (1, 1));
        assert_eq!(
            (refused_probe.modules_loaded(), refused_probe.launches()),
            (0, 0)
        );
    });
    runtime
}

#[test]
fn fused_install_requires_the_backend_context_owner() {
    let first = CudaProvider::try_new(0, "fused-context-owner").unwrap();
    let clone = first.clone();
    let other = CudaProvider::try_new(0, "fused-context-owner").unwrap();
    assert_ne!(first.identity(), other.identity());

    // Each installation creates a distinct backend wrapper. All wrappers issued by
    // this context remain compatible, even with another catalog still alive.
    let same = install_and_compute(&first, &first, &other);
    let cloned = install_and_compute(&first, &clone, &other);
    let reverse = install_and_compute(&clone, &first, &other);
    let distinct = install_and_compute(&other, &other, &first);
    drop((same, cloned, reverse, distinct));

    let after_teardown = install_and_compute(&clone, &clone, &other);
    drop(after_teardown);
}

#[test]
fn fused_install_requires_the_backend_context_owner_on_second_ordinal() {
    // Requires two CUDA devices.
    let (Ok(first), Ok(second)) = (
        CudaProvider::try_new(0, "fused-cross-ordinal-owner"),
        CudaProvider::try_new(1, "fused-cross-ordinal-owner"),
    ) else {
        return;
    };
    assert_ne!(first.identity(), second.identity());

    let first_runtime = install_and_compute(&first, &first.clone(), &second);
    let second_runtime = install_and_compute(&second, &second.clone(), &first);
    drop((first_runtime, second_runtime));
}
