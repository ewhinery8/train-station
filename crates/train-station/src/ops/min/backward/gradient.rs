//! `amin`/`amax` VJP: the saved input determines ties; half divides in F32.

use crate::dtype::{Bf16, F16, F32_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::execution::Value;
use crate::ops::min::real::Source;
use crate::ops::min::scatter::{Scatter, scatter};
use crate::ops::min::tiles::Real;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::tensor::Tensor;

pub(crate) fn extreme_vjp(
    pair: (&Tensor, &Tensor),
    options: &ReduceOptions,
    minimum: bool,
) -> Result<Tensor, TensorError> {
    let dtype = pair.1.dtype().identity();
    if dtype == F32_DTYPE.identity() {
        gradient::<f32>(pair, options, minimum)
    } else if dtype == F64_DTYPE.identity() {
        gradient::<f64>(pair, options, minimum)
    } else if dtype == crate::dtype::F16_DTYPE.identity() {
        gradient::<F16>(pair, options, minimum)
    } else {
        gradient::<Bf16>(pair, options, minimum)
    }
}

fn gradient<E: Real + LaneElement>(
    pair: (&Tensor, &Tensor),
    options: &ReduceOptions,
    minimum: bool,
) -> Result<Tensor, TensorError> {
    let (cotangent, input) = pair;
    let plan = Reduction::prepare(input.shape(), options)?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<E>(runtime, input.shape(), input.value().dtype())?;
    let input_lease = Value::realize(input.value())?;
    let grad_lease = Value::realize(cotangent.value())?;

    let source = Source::<E> {
        pointer: input_lease.as_ptr().cast(),
        layout: input.layout(),
        plan: &plan,
        packed: plan.packed_suffix(input.layout()),
    };

    scatter(&Scatter {
        source: &source,
        cotangent: grad_lease.as_ptr(),
        cotangent_layout: cotangent.layout(),
        destination: checked.allocation.as_mut_ptr().cast(),
        minimum,
        runtime,
    });

    drop(grad_lease);
    drop(input_lease);
    Ok(publish_checked(runtime, checked))
}
