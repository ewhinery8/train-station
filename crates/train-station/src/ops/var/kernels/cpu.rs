//! Two-pass variance. Both sums are the canonical tree. `n <= correction` divides by zero.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::{IdentityLeaf, LeafMap};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::row_walk::{RowLeaf, RowSource, SyncOut, for_output_rows};
use crate::ops::shared::simd::Isa;

use crate::ops::var::VarOptions;

crate::reduction_isa_kernels!(
    with_isa VarOptions,
    crate::ops::var::moment_supports,
    crate::ops::var::moment_configs,
    run_var,
    VarCpuScalarKernel,
    VarCpuSseKernel,
    VarCpuAvx2Kernel,
    VarCpuAvx512Kernel
);

fn run_var(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    fill_moment(options, call, false, isa)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_moment(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    take_sqrt: bool,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype != crate::dtype::F32_DTYPE.identity() {
        return super::typed::fill_moment(options, call, (take_sqrt, isa));
    }

    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), &options.reduce())?;
    let count = plan.output_count();
    if count == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let output = SyncOut::new(call.outputs()[0].as_mut_ptr());
    let base = call.outputs()[0].spec().layout.byte_offset();
    let source = RowSource {
        ptr: call.inputs()[0].as_ptr(),
        layout: call.inputs()[0].spec().layout,
        plan: &plan,
    };
    let correction = options.correction();
    let extent = plan.reduced_extent();
    for_output_rows(call, count, move |row| {
        let leaf = RowLeaf::new(source, row, isa);
        let value = moment_value(&leaf, extent, correction, take_sqrt);
        output.store(base, row, value);
    })?;

    Ok(KernelOutcome::Ready)
}

#[allow(clippy::too_many_arguments)]
fn moment_value(leaf: &RowLeaf<'_>, extent: usize, correction: usize, take_sqrt: bool) -> f32 {
    if extent == 0 {
        return f32::NAN;
    }

    let total = leaf.sum(IdentityLeaf);
    let mean = (f64::from(total) / extent as f64) as f32;
    let squares = leaf.sum(CenteredSquare(mean));

    // ATen divides by max(0, n - correction): a zero divisor gives +Inf for a positive sum of
    // squares and NaN for a zero or NaN sum, by IEEE division, rather than a forced NaN.
    let denom = extent.saturating_sub(correction) as f64;
    let variance = (f64::from(squares) / denom) as f32;

    if take_sqrt { variance.sqrt() } else { variance }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CenteredSquare(f32);

impl LeafMap for CenteredSquare {
    #[inline(always)]
    fn scalar(self, value: f32) -> f32 {
        let delta = value - self.0;
        delta * delta
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, value: L) -> L {
        let delta = value.sub(L::splat(self.0));
        delta.mul(delta)
    }
}
