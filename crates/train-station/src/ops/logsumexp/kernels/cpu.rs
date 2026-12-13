//! One canonical max-sum per output row, then `max + log(sum)`.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::maxsum::{canonical_max_sum, packed_max_sum};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::{RowSource, SyncOut, for_output_rows, read_step};
use crate::ops::shared::simd::Isa;

/// Portable log-sum-exp for real floating CPU tensors.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogSumExpCpuScalarKernel;

/// SSE log-sum-exp for real floating CPU tensors.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogSumExpCpuSseKernel;

/// AVX2 log-sum-exp for real floating CPU tensors.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogSumExpCpuAvx2Kernel;

/// AVX-512 log-sum-exp for real floating CPU tensors.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct LogSumExpCpuAvx512Kernel;

crate::ops::shared::row_walk::impl_reduction_kernels!(
    with_isa ReduceOptions,
    crate::ops::logsumexp::logsumexp_supports,
    crate::ops::logsumexp::configurations,
    run_logsumexp,
    LogSumExpCpuScalarKernel,
    LogSumExpCpuSseKernel,
    LogSumExpCpuAvx2Kernel,
    LogSumExpCpuAvx512Kernel
);

fn run_logsumexp(
    options: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if let Some(lane) = IntLane::of(dtype) {
        return super::integer::run(options, call, lane);
    }
    if dtype == F64_DTYPE.identity() {
        return super::typed::run::<f64>(options, call, isa);
    }
    if dtype == F16_DTYPE.identity() {
        return super::typed::run::<F16>(options, call, isa);
    }
    if dtype == BF16_DTYPE.identity() {
        return super::typed::run::<Bf16>(options, call, isa);
    }

    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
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
    let packed = plan.reduced().len() == 1 && source.layout.byte_strides()[plan.reduced()[0]] == 4;
    let isa = isa.filter(|_| packed);

    for_output_rows(call, count, move |row| {
        let value = log_sum_exp(&source, row, isa);
        output.store(base, row, value);
    })?;

    Ok(KernelOutcome::Ready)
}

/// `max + ln(sum)` for a finite maximum, whose sum lies in `[1, n]`. An empty
/// row is `-Inf`; a NaN, `+Inf` or all-`-Inf` row publishes its maximum.
fn log_sum_exp(source: &RowSource<'_>, row: usize, isa: Option<Isa>) -> f32 {
    let extent = source.plan.reduced_extent();
    let stats = if isa.is_some() && extent > 0 {
        let origin = source.plan.element_offset(source.layout, (row, 0));
        // SAFETY: row binding proves extent initialized packed F32 values; the selected
        // configuration belongs to an ISA kernel whose supports checked host eligibility.
        unsafe { packed_max_sum(source.ptr.add(origin).cast(), extent, isa) }
    } else {
        canonical_max_sum(extent, |step| read_step(source, row, step))
    };

    if stats.max.is_finite() {
        stats.max + stats.sum.ln()
    } else {
        stats.max
    }
}
