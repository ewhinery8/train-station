//! Integer promotion is fused into the canonical F32 row loads.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::maxsum::canonical_max_sum;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::engine::IntElement;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::{RowSource, SyncOut, for_output_rows};

pub(in crate::ops::logsumexp) fn run(
    options: &ReduceOptions,
    call: &mut KernelCall<'_>,
    lane: IntLane,
) -> Result<KernelOutcome, TensorError> {
    match lane {
        IntLane::U8 => run_typed::<u8>(options, call),
        IntLane::I8 => run_typed::<i8>(options, call),
        IntLane::U16 => run_typed::<u16>(options, call),
        IntLane::I16 => run_typed::<i16>(options, call),
        IntLane::U32 => run_typed::<u32>(options, call),
        IntLane::I32 => run_typed::<i32>(options, call),
        IntLane::U64 => run_typed::<u64>(options, call),
        IntLane::I64 => run_typed::<i64>(options, call),
        IntLane::U128 => run_typed::<u128>(options, call),
        IntLane::I128 => run_typed::<i128>(options, call),
    }
}

fn run_typed<T: IntElement>(
    options: &ReduceOptions,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().shape(), options)?;
    let source = RowSource {
        ptr: call.inputs()[0].as_ptr(),
        layout: call.inputs()[0].spec().layout,
        plan: &plan,
    };
    let output = SyncOut::new(call.outputs()[0].as_mut_ptr());
    let base = call.outputs()[0].spec().layout.byte_offset();

    for_output_rows(call, plan.output_count(), |row| {
        let stats = canonical_max_sum(plan.reduced_extent(), |step| read::<T>(&source, row, step));
        let value = if stats.max.is_finite() {
            stats.max + stats.sum.ln()
        } else {
            stats.max
        };
        output.store(base, row, value);
    })?;
    Ok(KernelOutcome::Ready)
}

#[inline(always)]
fn read<T: IntElement>(source: &RowSource<'_>, row: usize, step: usize) -> f32 {
    let offset = source.plan.element_offset(source.layout, (row, step));
    // SAFETY: the admitted integer lane matches T; this logical row element is initialized.
    // Bool uses u8 and its constructor guarantees the canonical byte.
    unsafe { source.ptr.add(offset).cast::<T>().read_unaligned() }.to_f32()
}
