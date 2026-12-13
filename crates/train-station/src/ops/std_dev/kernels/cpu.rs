//! Standard deviation kernel. Same two canonical sums as variance, then `sqrt`.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::simd::Isa;
use crate::ops::var::{VarOptions, fill_moment, moment_configs, moment_supports};

crate::reduction_isa_kernels!(
    with_isa VarOptions,
    moment_supports,
    moment_configs,
    run_std,
    StdCpuScalarKernel,
    StdCpuSseKernel,
    StdCpuAvx2Kernel,
    StdCpuAvx512Kernel
);

fn run_std(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    fill_moment(options, call, true, isa)
}
