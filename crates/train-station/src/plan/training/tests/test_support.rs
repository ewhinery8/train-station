//! Individually registered Add catalogs with optional differentiation.
use crate::kernel::{KernelIdentity, KernelSpec};
use crate::kernels::AddCpuScalarKernel;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, OperationDomain,
    OperationIdentity, OperationSpec, OutputAlias, RankConstraint,
};
use crate::ops::{Add, shared::predicate::F32_DTYPES};
use crate::plan::compile::tests::builder_with;
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading, ProviderIdentity};
use crate::{F32_DTYPE, Runtime};

pub(in super::super) fn add_runtime(derivative: bool) -> Runtime {
    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::NONE);
    builder.register_dtype(F32_DTYPE).unwrap();
    builder.register_device(CPU_DEVICE).unwrap();

    let identity = OperationIdentity {
        name: "add",
        version: "1.0.0",
    };

    builder
        .register_operation::<Add>(OperationSpec {
            identity,
            domain: OperationDomain {
                dtypes: DtypeDomain::OneOf(F32_DTYPES),
                devices: DeviceDomain::OneOf(&[CPU_DEVICE]),
                ranks: RankConstraint::Any,
            },
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(2),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            KernelSpec {
                operation: identity,
                identity: KernelIdentity {
                    name: "add_cpu_scalar",
                    version: "1.0.0",
                },
                priority: 0,
                provider: ProviderIdentity::of::<AddCpuScalarKernel>("1.0.0"),
            },
            AddCpuScalarKernel,
        )
        .unwrap();

    if derivative {
        builder.register_differentiation::<Add>().unwrap();
    }

    builder.build().unwrap()
}
