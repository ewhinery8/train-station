use std::marker::PhantomData;

use crate::kernel::{
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::OperationIdentity;
use crate::ops::Matmul;
use crate::runtime::ProviderIdentity;
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, TensorError};

#[test]
fn kernel_preflight_matches_registration_without_mutation() {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let before = (builder.kernels.len(), builder.providers.len());

    let spec = KernelSpec {
        operation: OperationIdentity {
            name: "add",
            version: "1.0.0",
        },
        identity: KernelIdentity {
            name: "preflight",
            version: "1",
        },
        provider: ProviderIdentity::of::<Declined<()>>("1"),
        priority: 10,
    };

    for invalid in [
        KernelSpec {
            operation: OperationIdentity {
                name: "missing",
                version: "1",
            },
            ..spec
        },
        KernelSpec {
            identity: KernelIdentity {
                name: "",
                ..spec.identity
            },
            ..spec
        },
        KernelSpec {
            identity: KernelIdentity {
                version: "",
                ..spec.identity
            },
            ..spec
        },
        KernelSpec {
            provider: ProviderIdentity::of::<Declined<()>>(""),
            ..spec
        },
    ] {
        let checked = builder
            .validate_kernel_registration::<Declined<()>>(invalid)
            .unwrap_err();
        let registered = builder
            .register_kernel(invalid, Declined::<()>(PhantomData))
            .unwrap_err();

        assert_eq!(checked.kind(), registered.kind());
        assert_eq!(checked.message(), registered.message());
        assert_eq!(checked.kind(), ErrorKind::Catalog);
        assert_eq!((builder.kernels.len(), builder.providers.len()), before);
    }

    let checked = builder
        .validate_kernel_registration::<Declined<Matmul>>(spec)
        .unwrap_err();
    let registered = builder
        .register_kernel(spec, Declined::<Matmul>(PhantomData))
        .unwrap_err();

    assert_eq!(checked.kind(), registered.kind());
    assert_eq!(checked.message(), registered.message());
    assert_eq!((builder.kernels.len(), builder.providers.len()), before);

    for _ in 0..2 {
        builder
            .validate_kernel_registration::<Declined<()>>(spec)
            .unwrap();
        assert_eq!((builder.kernels.len(), builder.providers.len()), before);
    }

    builder
        .register_kernel(spec, Declined::<()>(PhantomData))
        .unwrap();
    let after = (builder.kernels.len(), builder.providers.len());
    assert_eq!(after, (before.0 + 1, before.1 + 1));

    let checked = builder
        .validate_kernel_registration::<Declined<()>>(spec)
        .unwrap_err();
    let registered = builder
        .register_kernel(spec, Declined::<()>(PhantomData))
        .unwrap_err();

    assert_eq!(checked.kind(), registered.kind());
    assert_eq!(checked.message(), registered.message());
    assert_eq!(checked.message(), "duplicate kernel identity");
    assert_eq!((builder.kernels.len(), builder.providers.len()), after);

    builder.build().unwrap();
}

struct Declined<A>(PhantomData<A>);

// SAFETY: this metadata-only fixture declines every invocation and accesses no storage.
unsafe impl<A: Send + Sync + 'static> Kernel for Declined<A> {
    type Attributes = A;

    fn supports(&self, _: &A, _: KernelSignature<'_>) -> bool {
        false
    }

    fn run(&self, _: &A, _: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        panic!("a declined fixture cannot run")
    }
}
