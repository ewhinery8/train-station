//! Typed two-pass moment execution; independent rows retain the canonical leaf order.

use crate::dtype::{Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::row_walk::{RowSource, for_output_rows};
use crate::ops::shared::simd::Isa;
use crate::ops::var::VarOptions;
use crate::ops::var::kernels::typed_leaf::MomentRow;
use crate::ops::var::storage::{MomentFloat, MomentOutput, MomentStorage};

pub(in crate::ops::var) fn fill_moment(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    execution: (bool, Option<Isa>),
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if dtype == F64_DTYPE.identity() {
        run::<f64>(options, call, execution)
    } else if dtype == F16_DTYPE.identity() {
        run::<F16>(options, call, execution)
    } else {
        run::<Bf16>(options, call, execution)
    }
}

fn run<E: MomentStorage>(
    options: &VarOptions,
    call: &mut KernelCall<'_>,
    (take_sqrt, isa): (bool, Option<Isa>),
) -> Result<KernelOutcome, TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().shape(), &options.reduce())?;
    let source = RowSource {
        ptr: call.inputs()[0].as_ptr(),
        layout: call.inputs()[0].spec().layout,
        plan: &plan,
    };

    let base = call.outputs()[0].spec().layout.byte_offset();
    // SAFETY: the output lease includes its validated layout offset.
    let output = MomentOutput(unsafe { call.outputs()[0].as_mut_ptr().add(base) });

    let extent = plan.reduced_extent();
    let divisor = extent.saturating_sub(options.correction()) as f64;

    for_output_rows(call, plan.output_count(), |row| {
        let leaf = MomentRow::<E>::new(source, row, isa);
        let value = if extent == 0 {
            E::Float::from_f64(f64::NAN)
        } else {
            let mean = leaf.mean();
            let variance = E::Float::from_f64(leaf.sum(Some(mean)).to_f64() / divisor);
            if take_sqrt { variance.sqrt() } else { variance }
        };

        output.store::<E>(row, value);
    })?;

    Ok(KernelOutcome::Ready)
}
