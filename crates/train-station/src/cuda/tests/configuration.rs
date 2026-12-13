//! Public provider setup refuses missing prerequisites and oversized definitions.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::cuda::{CudaFusedProvider, CudaProvider, FusedOptions, FusedProbe};
use crate::kernel::{Kernel, KernelCall, KernelOutcome, KernelSignature};
use crate::ops::Matmul;
use crate::plan::Fusion;
use crate::runtime::{CpuExecutionOptions, CpuThreading, Provider};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, TensorError};

#[test]
fn provider_configuration_is_transactional_and_bounded() {
    let provider = CudaProvider::try_new(0, "configuration-retry").unwrap();
    kernel_collisions_leave_no_partial_installation(&provider);
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly));
    let error = provider.install_device(&mut builder).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(error.message().contains("canonical add"), "{error}");
    assert!(builder.registered_device(provider.identity()).is_none());

    BuiltinCpuProvider.install(&mut builder).unwrap();
    let probe = FusedProbe::new();
    let fused = CudaFusedProvider::try_new(&provider)
        .unwrap()
        .with_probe(Arc::clone(&probe));
    let error = fused.install(&mut builder).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(builder.registered_device(provider.identity()).is_none());

    let device = provider.install_device(&mut builder).unwrap();
    fused.install(&mut builder).unwrap();
    let backend = Arc::clone(builder.device_backend(device).unwrap());
    let error = provider.install_device(&mut builder).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Catalog);
    assert_eq!(builder.registered_device(provider.identity()), Some(device));
    assert!(Arc::ptr_eq(
        &backend,
        builder.device_backend(device).unwrap()
    ));
    assert_eq!(
        fused.install(&mut builder).unwrap_err().kind(),
        ErrorKind::Catalog
    );

    let runtime = builder.build().unwrap();
    let maximum = Fusion::builder(&runtime).limits().rank;

    for rank in [0, 1, maximum] {
        let definition = fused.definition(&runtime, rank).unwrap();

        assert_eq!(definition.input_count(), 3);
        assert_eq!(definition.nodes().len(), 2);
    }

    // usize::MAX would overflow Vec capacity before returning the documented error
    // if dimension collection preceded validation.
    for rank in [maximum + 1, u32::MAX as usize + 1, usize::MAX] {
        let error = fused.definition(&runtime, rank).expect_err("rank refused");

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(error.message(), "fusion rank budget exceeded");
        assert_eq!(
            fused.compile(&runtime, rank).unwrap_err().kind(),
            ErrorKind::Catalog
        );
    }

    for (block, width) in [
        (0, 4),
        (127, 4),
        (2048, 4),
        (256, 0),
        (256, 3),
        (256, 16),
        (u32::MAX, u32::MAX),
    ] {
        let options = FusedOptions::new().with_block(block).with_width(width);
        let error = fused.clone().options(options).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Catalog, "{block}/{width}: {error}");
    }

    let valid = fused
        .options(FusedOptions::new().with_block(1024).with_width(8))
        .unwrap();

    assert!(valid.definition(&runtime, 2).is_ok());
    assert_eq!(
        (probe.requests(), probe.modules_loaded(), probe.launches()),
        (0, 0, 0)
    );
}

#[test]
fn owned_labels_preserve_context_identity_across_clones() {
    let label = format!("enumerated-gpu-{}", 0);
    let provider = CudaProvider::try_new(0, label.clone()).unwrap();
    let clone = provider.clone();
    let separate = CudaProvider::try_new(0, label.clone()).unwrap();

    assert_eq!(provider.label(), label);
    assert_eq!(clone.label(), label);
    assert_eq!(clone.identity(), provider.identity());
    assert_eq!(clone.provider_identity(), provider.provider_identity());
    assert_ne!(separate.identity(), provider.identity());
    assert_ne!(separate.provider_identity(), provider.provider_identity());
    assert_eq!(provider.identity().context(), "cuda");

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let first = provider.install_device(&mut builder).unwrap();
    let second = separate.install_device(&mut builder).unwrap();
    assert_ne!(first, second);

    let fused = CudaFusedProvider::try_new(&provider).unwrap();
    let separate_fused = CudaFusedProvider::try_new(&separate).unwrap();
    assert_ne!(
        fused.provider_identity(),
        separate_fused.provider_identity()
    );
    fused.install(&mut builder).unwrap();
    separate_fused.install(&mut builder).unwrap();
    assert!(builder.build().is_ok());
}

fn kernel_collisions_leave_no_partial_installation(provider: &CudaProvider) {
    let retry = CudaProvider::try_new(0, "configuration-collision-retry").unwrap();

    for index in 0..5 {
        let mut builder = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .install(BuiltinCpuProvider)
            .unwrap();
        let prospective = builder
            .validate_device_registration(provider.identity())
            .unwrap();
        let specs =
            crate::cuda::kernels::registrations(&builder, &provider.context, prospective).unwrap();

        // The fixture reserves an identity, not the prospective device's priority.
        let mut collision = specs[index];
        collision.priority = 10_000;
        if index < 4 {
            builder
                .register_kernel(collision, Blocked::<()>(PhantomData))
                .unwrap();
        } else {
            builder
                .register_kernel(collision, Blocked::<Matmul>(PhantomData))
                .unwrap();
        }

        let error = provider.install_device(&mut builder).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(error.message(), "duplicate kernel identity");
        assert!(builder.registered_device(provider.identity()).is_none());
        assert!(builder.device_backend(prospective).is_none());
        assert_eq!(
            builder
                .validate_device_registration(provider.identity())
                .unwrap(),
            prospective
        );

        let device = retry.install_device(&mut builder).unwrap();
        assert_eq!(device.index(), prospective.index());
        let runtime = builder.build().unwrap();

        let collisions = runtime
            .catalog()
            .kernels()
            .iter()
            .filter(|kernel| {
                kernel.provider() == specs[index].provider
                    && kernel.identity().name == provider.identity().context
            })
            .collect::<Vec<_>>();

        assert_eq!(
            collisions.len(),
            1,
            "partial registration before collision {index}"
        );
        assert_eq!(collisions[0].identity(), specs[index].identity);
        assert_eq!(collisions[0].operation(), specs[index].operation);
    }
}

struct Blocked<A>(PhantomData<A>);

// SAFETY: this metadata-only fixture declines every invocation and accesses no storage.
unsafe impl<A: Send + Sync + 'static> Kernel for Blocked<A> {
    type Attributes = A;

    fn supports(&self, _: &A, _: KernelSignature<'_>) -> bool {
        false
    }

    fn run(&self, _: &A, _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        panic!("a declined fixture cannot run")
    }
}
