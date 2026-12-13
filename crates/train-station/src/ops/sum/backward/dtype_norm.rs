//! Norm VJP converts primal values in bounded load tiles and reuses the existing derivative.

use crate::TensorError;
use crate::dtype::{Bf16, F16, NumericKind};
use crate::execution::Value;
use crate::ops::norm::{NormFloat, fill_loaded};
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::reduction::Reduction;
use crate::tensor::Tensor;

use crate::ops::sum::kernels::dtype_arithmetic::Storage;
use crate::ops::sum::kernels::dtype_load::{ConvertedRow, Mapping, store};
use crate::ops::sum::kernels::dtyped::Request;

pub(in crate::ops::sum) fn vjp(
    request: &Request,
    input: &Tensor,
    pair: (&Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    if matches!(
        NumericKind::from_identity(request.dtype),
        Some(NumericKind::C64 | NumericKind::C128)
    ) {
        return crate::ops::norm::complex_gradient(
            (&request.options, request.power()),
            (input, pair.0, pair.1),
        );
    }

    match NumericKind::from_identity(request.dtype).expect("real floating output") {
        NumericKind::F32 => compute::<f32>(request, input, pair),
        NumericKind::F64 => compute::<f64>(request, input, pair),
        NumericKind::F16 => compute::<F16>(request, input, pair),
        _ => compute::<Bf16>(request, input, pair),
    }
}

fn compute<S: Storage>(
    request: &Request,
    input: &Tensor,
    pair: (&Tensor, &Tensor),
) -> Result<Tensor, TensorError>
where
    S::Accumulator: NormFloat,
{
    let (output, seed) = pair;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<S>(runtime, input.shape(), seed.value().dtype())?;
    let plan = Reduction::prepare(input.shape(), &request.options)?;
    let source_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let seed_lease = Value::realize(seed.value())?;

    let source_kind =
        NumericKind::from_identity(input.dtype().identity()).expect("built-in source");
    let destination = checked.allocation.as_mut_ptr();

    for row in 0..plan.output_count() {
        let mut source = ConvertedRow::<S>::new(
            (source_lease.as_ptr(), input.layout(), source_kind),
            Mapping::Reduction(&plan, row),
        );

        // SAFETY: row belongs to the validated output and cotangent layouts, both of storage S.
        let (norm, seed) = unsafe {
            (
                output_lease
                    .as_ptr()
                    .add(logical_offset(output.layout(), row))
                    .cast::<S>()
                    .read_unaligned()
                    .widen(),
                seed_lease
                    .as_ptr()
                    .add(logical_offset(seed.layout(), row))
                    .cast::<S>()
                    .read_unaligned()
                    .widen(),
            )
        };

        fill_loaded(
            (request.power(), plan.reduced_extent()),
            (norm, seed),
            (
                |index| source.read(index).widen(),
                |index, value| {
                    store(
                        destination,
                        plan.element_offset(&checked.layout, (row, index)),
                        S::narrow(value),
                    )
                },
            ),
        );
    }

    Ok(publish_checked(runtime, checked))
}
