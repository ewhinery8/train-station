//! Sequential prefix products. Parallelism is across the other axes.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::scan::{ScanKind, run_scan};
use crate::ops::shared::simd::Isa;

crate::unary_attr_kernels_with!(
    i64,
    run_cumprod,
    crate::ops::shared::predicate::supports_unary_half,
    CumProdCpuScalarKernel,
    CumProdCpuSseKernel,
    CumProdCpuAvx2Kernel,
    CumProdCpuAvx512Kernel,
    crate::ops::shared::cpu::scan_configs
);

crate::unary_attr_kernels_with!(
    i64,
    run_cumprod,
    crate::ops::shared::predicate::supports_unary_f64,
    CumProdF64CpuScalarKernel,
    CumProdF64CpuSseKernel,
    CumProdF64CpuAvx2Kernel,
    CumProdF64CpuAvx512Kernel
);

fn run_cumprod(
    dim: &i64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if dtype == F64_DTYPE.identity() {
        crate::ops::cumsum::scan::run::<f64>((*dim, ScanKind::Prod), isa, call)
    } else if dtype == F16_DTYPE.identity() {
        crate::ops::cumsum::scan::run::<F16>((*dim, ScanKind::Prod), isa, call)
    } else if dtype == BF16_DTYPE.identity() {
        crate::ops::cumsum::scan::run::<Bf16>((*dim, ScanKind::Prod), isa, call)
    } else {
        run_scan(*dim, ScanKind::Prod, isa, call)
    }
}
