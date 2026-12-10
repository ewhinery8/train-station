//! Metadata-only injected hardware, plus real broadcast-gradient leaf execution.

use crate::error::TensorError;
use crate::kernel::{
    DispatchMode, IsaLane, Kernel, KernelCall, KernelFeature, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::Add;
use crate::ops::shared::canonical::{LeafKind, take_executed_leaves};
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, Catalog, CpuExecutionOptions, CpuFeatures, CpuThreading,
    ProviderIdentity, Runtime,
};
use crate::tensor::Tensor;

#[test]
fn injected_avx512_requires_opt_in_for_selection_tuning_and_leaves() {
    let layout = Layout::from_shape(&[65], 4).unwrap();
    let spec = TensorSpec::new(crate::F32_DTYPE.identity(), &layout, CPU_DEVICE);
    let signature = KernelSignature {
        inputs: &[spec, spec],
        outputs: &[spec],
        numerics: Numerics::STRICT,
    };

    for host in [CpuFeatures::ALL, CpuFeatures::ALL.with_avx512f(false)] {
        for requested in [None, Some(CpuFeatures::ALL), Some(CpuFeatures::NONE)] {
            let expected = match requested {
                Some(requested) => host.restrict(requested),
                None => host.with_avx512f(false),
            };
            let has_wide = expected.avx512f();
            let identity = if has_wide { "e3_avx512" } else { "e3_scalar" };
            let catalog = policy_catalog(host, requested, DispatchMode::automatic());
            assert_eq!(catalog.cpu_features(), expected);
            assert_eq!(
                LeafKind::from_features(catalog.cpu_features()) == LeafKind::Avx512,
                has_wide
            );
            assert_eq!(
                catalog
                    .lookup_kernel(&Add, signature)
                    .unwrap()
                    .identity()
                    .name,
                identity
            );

            let operation = catalog.operation_for::<Add>().unwrap();
            let candidates =
                super::super::eligible_kernels(&catalog, (operation.id(), &()), signature);
            let names: Vec<_> = candidates
                .iter()
                .map(|&index| catalog.kernels()[index as usize].identity().name)
                .collect();
            assert!(names.contains(&"e3_scalar"));
            assert_eq!(names.contains(&"e3_avx512"), has_wide);

            let forced = policy_catalog(host, requested, DispatchMode::force("e3_avx512", "1"));
            assert_eq!(forced.lookup_kernel(&Add, signature).is_some(), has_wide);
        }
    }
}

fn policy_catalog(
    host: CpuFeatures,
    requested: Option<CpuFeatures>,
    mode: DispatchMode,
) -> Catalog {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    if let Some(requested) = requested {
        builder = builder.cpu_features(requested);
    }
    builder = builder.dispatch_mode(mode);

    let operation = builder
        .operations
        .iter()
        .find(|operation| operation.identity().name == "add")
        .unwrap()
        .identity();

    // The injected host must never reach a real target-feature body or its host guard.
    builder.kernels.clear();

    for (name, priority, features) in [
        ("e3_scalar", 0, &[][..]),
        ("e3_avx512", 20, &[KernelFeature::new("avx512f")][..]),
    ] {
        builder
            .register_kernel_with_features(
                KernelSpec {
                    operation,
                    identity: KernelIdentity { name, version: "1" },
                    priority,
                    provider: ProviderIdentity::of::<PolicyKernel>("1"),
                },
                PolicyKernel,
                features,
            )
            .unwrap();
    }

    builder.catalog_for_host(host).unwrap()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct PolicyKernel;

// SAFETY: this fixture performs metadata selection only and refuses every execution.
unsafe impl Kernel for PolicyKernel {
    type Attributes = ();

    fn supports(&self, _: &(), _: KernelSignature<'_>) -> bool {
        true
    }

    fn run(&self, _: &(), _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        Err(TensorError::execution("metadata-only ISA policy fixture"))
    }
}

#[test]
fn broadcast_sum_to_executes_only_the_owning_runtime_f32_leaf() {
    let ambient = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for features in [CpuFeatures::NONE.with_sse2(true), CpuFeatures::NONE] {
        let runtime = masked_runtime(features);
        let kind = LeafKind::from_features(runtime.cpu_features());

        for count in [33, 65, 513, 1025] {
            let seeds: Vec<f32> = (0..count).map(|index| (index % 7) as f32 * 0.25).collect();
            let (leaf, output, seed) = runtime.enter(|| {
                let leaf = Tensor::from_slice(&[2.0f32])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let other = Tensor::zeros(&[count]).unwrap();
                let output = leaf.add(&other).unwrap();
                (leaf, output, Tensor::from_slice(&seeds).unwrap())
            });

            take_executed_leaves();
            runtime.clear_selected_paths();

            ambient.enter(|| {
                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();
            });

            assert_eq!(
                take_executed_leaves(),
                1 << kind as u8,
                "effective features: {:?}, count: {count}",
                runtime.cpu_features()
            );
            assert_sum_to_path(&runtime, "sum_to_cpu");

            let actual = leaf.grad().unwrap().to_vec::<f32>().unwrap()[0];
            let expected: f32 = seeds.iter().sum();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn broadcast_sum_to_executes_only_the_owning_runtime_f64_leaf() {
    let ambient = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for features in [CpuFeatures::NONE, CpuFeatures::NONE.with_sse2(true)] {
        let runtime = masked_runtime(features);
        let kind = LeafKind::from_features(runtime.cpu_features());

        for count in [33, 65, 513, 1025] {
            let seeds: Vec<f64> = (0..count).map(|index| (index % 7) as f64 * 0.25).collect();
            let (leaf, output, seed) = runtime.enter(|| {
                let leaf = Tensor::from_slice(&[2.0f64])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let other = Tensor::from_slice(&vec![0.0f64; count]).unwrap();
                let output = leaf.add(&other).unwrap();
                (leaf, output, Tensor::from_slice(&seeds).unwrap())
            });

            take_executed_leaves();
            runtime.clear_selected_paths();

            ambient.enter(|| {
                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();
            });

            assert_eq!(
                take_executed_leaves(),
                1 << kind as u8,
                "effective features: {:?}, count: {count}",
                runtime.cpu_features()
            );
            assert_sum_to_path(&runtime, "sum_to_f64_cpu");

            let actual = leaf.grad().unwrap().to_vec::<f64>().unwrap()[0];
            let expected: f64 = seeds.iter().sum();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

fn masked_runtime(features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn assert_sum_to_path(runtime: &Runtime, name: &str) {
    let paths = runtime.selected_paths();
    let paths: Vec<_> = paths.iter().filter(|path| path.name == name).collect();

    assert_eq!(paths.len(), 1, "{name}: {paths:?}");
    assert_eq!(
        paths[0].isa(),
        if runtime.cpu_features().sse2() {
            IsaLane::Sse
        } else {
            IsaLane::Scalar
        }
    );
}
