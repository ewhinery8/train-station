//! Canonical full-reduce sum. Every ISA and worker count evaluates the same tree.

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutput};
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::reduction::rows::reduce_input;

pub(in crate::ops::sum) fn execute_sum(
    call: &mut KernelCall<'_>,
    kind: LeafKind,
) -> Result<(), TensorError> {
    if crate::ops::shared::half_reduce::is_half(call.inputs()[0].spec().dtype) {
        return crate::ops::shared::half_reduce::execute::<{ crate::ops::shared::half_reduce::SUM }>(
            call,
            &crate::ReduceOptions::all(),
        );
    }

    let total = reduce_input(call, kind)?;
    write_scalar(&mut call.outputs()[0], total);
    Ok(())
}

fn write_scalar(output: &mut KernelOutput<'_>, total: f32) {
    let offset = output.spec().layout.byte_offset();
    let out = output.as_mut_ptr();
    // SAFETY: infer built a rank-0 f32 dest; realize gave exclusive storage.
    unsafe {
        out.add(offset).cast::<f32>().write(total);
    }
}
