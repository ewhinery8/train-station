//! Vector p-norm into the output lease. Sums use the canonical tree.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::LeafMap;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::row_walk::{RowLeaf, RowSource, SyncOut, for_output_rows, read_step};
use crate::ops::shared::simd::Isa;

use crate::ops::norm::{NormOptions, lacks_identity};

crate::reduction_isa_kernels!(
    with_isa NormOptions,
    crate::ops::norm::norm_supports,
    crate::ops::norm::configurations,
    run_norm,
    NormCpuScalarKernel,
    NormCpuSseKernel,
    NormCpuAvx2Kernel,
    NormCpuAvx512Kernel
);

fn run_norm(
    options: &NormOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[0].spec().dtype != crate::dtype::F32_DTYPE.identity() {
        return super::typed::dispatch(options, call, isa);
    }
    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), &options.reduce())?;

    if plan.empty_domain() && lacks_identity(options.p()) {
        return Err(crate::error::TensorError::new(
            crate::error::ErrorKind::Execution,
            "norm of an empty reduction has no identity",
        ));
    }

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
    #[allow(clippy::min_ident_chars)]
    let p = options.p();
    let extent = plan.reduced_extent();

    for_output_rows(call, count, move |row| {
        let value = if extent == 0 {
            0.0
        } else {
            finish_norm(&source, row, p, isa)
        };
        output.store(base, row, value);
    })?;

    Ok(KernelOutcome::Ready)
}

#[allow(clippy::min_ident_chars)]
#[allow(clippy::too_many_arguments)]
fn finish_norm(source: &RowSource<'_>, row: usize, p: f32, isa: Option<Isa>) -> f32 {
    let extent = source.plan.reduced_extent();

    if p == 0.0 {
        return count_nonzero(source, row, extent);
    }
    if p == f32::INFINITY {
        return extreme_abs(source, row, extent, true);
    }
    if p == f32::NEG_INFINITY {
        return extreme_abs(source, row, extent, false);
    }

    let leaf = RowLeaf::new(*source, row, isa);
    if p.to_bits() == 2.0f32.to_bits() {
        let sum = leaf.sum(Square);
        return sum.sqrt();
    }

    power_norm(&leaf, p)
}

fn count_nonzero(source: &RowSource<'_>, row: usize, extent: usize) -> f32 {
    let mut count = 0usize;
    for step in 0..extent {
        if read_step(source, row, step) != 0.0 {
            count += 1;
        }
    }

    count as f32
}

#[allow(clippy::too_many_arguments)]
fn extreme_abs(source: &RowSource<'_>, row: usize, extent: usize, maximum: bool) -> f32 {
    let mut best = if maximum { 0.0f32 } else { f32::INFINITY };

    for step in 0..extent {
        let value = read_step(source, row, step).abs();
        if value.is_nan() {
            return f32::NAN;
        }
        best = if maximum {
            best.max(value)
        } else {
            best.min(value)
        };
    }

    best
}

#[allow(clippy::min_ident_chars)]
fn power_norm(leaf: &RowLeaf<'_>, p: f32) -> f32 {
    // `p` is finite and nonzero here, so `powf` keeps a NaN lane NaN and the
    // sum NaN. `|0|^p` is `+Inf` for `p < 0`; the root of that sum is 0,
    // matching `linalg.vector_norm`.
    let sum = leaf.sum(AbsPower(p));
    sum.powf(1.0 / p)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Square;

impl LeafMap for Square {
    #[inline(always)]
    fn scalar(self, value: f32) -> f32 {
        value * value
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    fn pack<L: Lanes>(self, value: L) -> L {
        value.mul(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AbsPower(f32);

impl LeafMap for AbsPower {
    #[inline(always)]
    fn scalar(self, value: f32) -> f32 {
        value.abs().powf(self.0)
    }
}
