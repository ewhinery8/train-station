//! F64 `matmul` kernels: the ascending-K FMA chain on F64 registers, one kernel per ISA.
//! A product with one output column is the fused sum tree instead (`super::column`).

use crate::dtype::F64_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelFeature, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

use crate::ops::matmul::{MATMUL, Matmul, supports_dtype};

const KERNEL_VERSION: &str = "1.0.0";

/// F64 matmul on one instruction set: `ISA` is 0 scalar, 1 SSE2 (a scalar arithmetic tier),
/// 2 AVX2+FMA, 3 AVX-512F.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulF64CpuKernel<const ISA: u8>;

impl<const ISA: u8> MatmulF64CpuKernel<ISA> {
    const ISA_TAG: Option<Isa> = match ISA {
        0 => None,
        1 => Some(Isa::Sse),
        2 => Some(Isa::Avx2),
        3 => Some(Isa::Avx512),
        _ => panic!("matmul kernel ISA tag is 0..=3"),
    };
}

// SAFETY: same layout and alias contract as the F32 kernels, for F64: supports admits
// signatures infer produces; the destination is fully initialized; empty outputs write
// nothing; empty K writes zeros and reads nothing. K stays ascending with one fma per term.
unsafe impl<const ISA: u8> Kernel for MatmulF64CpuKernel<ISA> {
    type Attributes = Matmul;

    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        supports_dtype(&F64_DTYPE, attributes, signature) && Isa::optional_available(Self::ISA_TAG)
    }

    fn configurations(
        &self,
        _attributes: &Matmul,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        // SSE is a scalar arithmetic tier (no real SSE body), as for F32.
        let lane = match Self::ISA_TAG {
            None | Some(Isa::Sse) => IsaLane::Scalar,
            Some(isa) => isa.lane(),
        };
        super::cpu::matmul_configs(query, lane)
    }

    fn run(
        &self,
        _attributes: &Matmul,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        match Self::ISA_TAG {
            None => super::cpu::matmul_cpu_configured::<f64>(&mut call)?,
            Some(isa) => super::gemm::run_matmul::<f64>(isa, &mut call)?,
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::matmul) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        spec("matmul_f64_cpu_scalar", DEFAULT_KERNEL_PRIORITY - 1),
        MatmulF64CpuKernel::<0>,
    )?;
    register(
        builder,
        (Isa::Avx512, "matmul_f64_cpu_avx512"),
        MatmulF64CpuKernel::<3>,
    )?;
    register(
        builder,
        (Isa::Avx2, "matmul_f64_cpu_avx2"),
        MatmulF64CpuKernel::<2>,
    )?;
    register(
        builder,
        (Isa::Sse, "matmul_f64_cpu_sse"),
        MatmulF64CpuKernel::<1>,
    )
}

fn register(
    builder: &mut RuntimeBuilder,
    named: (Isa, &'static str),
    kernel: impl Kernel<Attributes = Matmul>,
) -> Result<(), TensorError> {
    let (isa, name) = named;
    register_specialist(
        builder,
        SpecialistReg {
            // One step beside the F32 kernel of the same ISA: a catalog allows one kernel per priority.
            spec: spec(name, isa.priority() + 1),
            kernel,
            // AVX2 bodies emit `vfmadd`, and FMA3 is a separate bit from AVX2.
            feature: if isa == Isa::Avx2 {
                KernelFeature::new("fma")
            } else {
                isa.feature()
            },
        },
    )
}

fn spec(name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation: OperationIdentity {
            name: MATMUL.name,
            version: MATMUL.version,
        },
        identity: KernelIdentity {
            name,
            version: KERNEL_VERSION,
        },
        priority,
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    }
}
