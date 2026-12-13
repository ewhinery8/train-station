use crate::error::TensorError;
use crate::kernel::{
    DispatchMode, Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::ops::matmul::kernels::microkernel::double::MicroPathF64;
use crate::ops::matmul::kernels::microkernel::{GemmElement, MicroPath};
use crate::ops::matmul::{MATMUL, Matmul, kernels::gemm, supports_dtype};
use crate::ops::shared::simd::{CpuFeatures, Isa};
use crate::runtime::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuThreading, ProviderIdentity, Runtime,
};
use crate::{F32_DTYPE, F64_DTYPE, Tensor};

#[test]
fn packed_microkernels_never_restore_masked_features() {
    for features in [CpuFeatures::NONE, CpuFeatures::NONE.with_sse2(true)] {
        for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
            assert_eq!(f32::select(isa, features, (6, 16)), MicroPath::Scalar);
            assert_eq!(f64::select(isa, features, (6, 8)), MicroPathF64::Scalar);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let fma = CpuFeatures::NONE.with_fma(true);
        assert_eq!(f32::select(Isa::Sse, fma, (1, 1)), MicroPath::ScalarFma);
        assert_eq!(f64::select(Isa::Sse, fma, (1, 1)), MicroPathF64::ScalarFma);
        // AVX-512 kernels are disabled: even every feature selects no AVX-512 tile.
        assert_eq!(
            f32::select(Isa::Avx512, CpuFeatures::ALL, (14, 32)),
            MicroPath::ScalarFma
        );
        assert_eq!(
            f64::select(Isa::Avx512, CpuFeatures::ALL, (14, 16)),
            MicroPathF64::ScalarFma
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct RuntimeMaskKernel(CpuFeatures);

// SAFETY: supports validates real matmul geometry; the existing joined GEMM
// initializes every exclusive output using only the call's effective features.
unsafe impl Kernel for RuntimeMaskKernel {
    type Attributes = Matmul;

    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        supports_dtype(&F32_DTYPE, attributes, signature)
            || supports_dtype(&F64_DTYPE, attributes, signature)
    }

    fn run(&self, _: &Matmul, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        assert_eq!(call.cpu_features(), self.0);
        if call.inputs()[0].spec().dtype == F32_DTYPE.identity() {
            assert_eq!(
                gemm::setup::schedule_from::<f32>(Isa::Sse, &call).micro,
                MicroPath::Scalar
            );
            gemm::run_matmul::<f32>(Isa::Sse, &mut call)?;
        } else {
            assert_eq!(
                gemm::setup::schedule_from::<f64>(Isa::Sse, &call).micro,
                MicroPathF64::Scalar
            );
            gemm::run_matmul::<f64>(Isa::Sse, &mut call)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

#[test]
fn packed_microkernels_bind_the_owning_runtime_features() {
    let ambient = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for features in [CpuFeatures::NONE, CpuFeatures::NONE.with_sse2(true)] {
        for threading in [CpuThreading::CallerOnly, CpuThreading::HelpersAllowed] {
            let effective = CpuFeatures::detect().restrict(features);
            let mut builder = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_threading(threading))
                .dispatch_mode(DispatchMode::force("e3_packed_runtime", "1"))
                .install(BuiltinCpuProvider)
                .unwrap();

            builder
                .register_kernel(
                    KernelSpec {
                        operation: MATMUL,
                        identity: KernelIdentity {
                            name: "e3_packed_runtime",
                            version: "1",
                        },
                        priority: 100_003,
                        provider: ProviderIdentity::of::<RuntimeMaskKernel>("1"),
                    },
                    RuntimeMaskKernel(effective),
                )
                .unwrap();

            let runtime = builder.build().unwrap();
            let (f32_output, f64_output) = runtime.enter(|| {
                let f32_input = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
                let f64_input = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
                (
                    f32_input.matmul(&f32_input).unwrap(),
                    f64_input.matmul(&f64_input).unwrap(),
                )
            });

            ambient.enter(|| {
                assert_eq!(f32_output.to_vec::<f32>().unwrap(), [7.0, 10.0, 15.0, 22.0]);
                assert_eq!(f64_output.to_vec::<f64>().unwrap(), [7.0, 10.0, 15.0, 22.0]);
            });
        }
    }
}
