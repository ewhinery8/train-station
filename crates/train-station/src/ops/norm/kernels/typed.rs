//! F64 and half forward norms with the canonical accumulator tree.

use crate::dtype::{Bf16, F16};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::row_walk::{RowSource, for_output_rows};
use crate::ops::shared::simd::Isa;

use crate::ops::norm::NormOptions;
use crate::ops::norm::element::{NormFloat, NormStorage};
use crate::ops::norm::row::{NormOutput, NormRow};

pub(in crate::ops::norm) fn execute<S: NormStorage>(
    options: &NormOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let plan = Reduction::prepare(input.spec().shape(), &options.reduce())?;
    let source = RowSource {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
    };
    let output = NormOutput::new(call.outputs()[0].as_mut_ptr());
    let base = call.outputs()[0].spec().layout.byte_offset();

    for_output_rows(call, plan.output_count(), move |row| {
        let source = NormRow::<S>::new(source, row);
        output.store::<S>((base, row), finish(&source, options.p(), isa));
    })?;

    Ok(KernelOutcome::Ready)
}

fn finish<S: NormStorage>(row: &NormRow<'_, S>, order: f32, isa: Option<Isa>) -> S::Accumulator {
    if order == 0.0 {
        return S::Accumulator::count(
            (0..row.extent())
                .filter(|&step| row.read(step) != S::Accumulator::ZERO)
                .count(),
        );
    }

    // ATen handles singleton reductions as abs, avoiding powers that overflow or underflow.
    if row.extent() == 1 {
        return row.read(0).abs();
    }

    if order.is_infinite() {
        let mut best = if order > 0.0 {
            S::Accumulator::ZERO
        } else {
            S::Accumulator::INFINITY
        };

        for step in 0..row.extent() {
            let value = row.read(step).abs();
            if value.is_nan() {
                return S::Accumulator::NAN;
            }
            if (order > 0.0 && value > best) || (order < 0.0 && value < best) {
                best = value;
            }
        }

        return best;
    }

    let sum = row.sum(order, isa);
    if order == 2.0 {
        sum.sqrt()
    } else {
        sum.pow(S::Accumulator::ONE / S::Accumulator::order(order))
    }
}

pub(in crate::ops::norm) fn dispatch(
    options: &NormOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if dtype == crate::dtype::F64_DTYPE.identity() {
        execute::<f64>(options, call, isa)
    } else if dtype == crate::dtype::F16_DTYPE.identity() {
        execute::<F16>(options, call, isa)
    } else {
        execute::<Bf16>(options, call, isa)
    }
}
