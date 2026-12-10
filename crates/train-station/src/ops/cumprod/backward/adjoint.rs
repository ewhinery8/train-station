//! Product VJP from the primal input and rounded output, both saved in their primal dtype.
//! Half arithmetic stays in F32 until each final gradient store.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::ops::cumsum::scan::ScanElement;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::axis_rows::reduced_axis;
use crate::ops::shared::complex;
use crate::ops::shared::int::dispatch::IntLane;
use crate::tensor::Tensor;

pub(in crate::ops::cumprod) fn cumprod_vjp(
    seed: &Tensor,
    (input, output): (&Tensor, &Tensor),
    dim: i64,
) -> Result<Tensor, TensorError> {
    let dtype = input.dtype().identity();
    if complex::dtype(dtype).is_some() {
        return crate::ops::cumsum::backward::complex_grad::product(seed, (input, output), dim);
    }
    if IntLane::of(dtype).is_some() {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "integer and bool scans have no gradient",
        ));
    }

    match dtype {
        dtype if dtype == F64_DTYPE.identity() => product::<f64>(seed, (input, output), dim),
        dtype if dtype == F16_DTYPE.identity() => product::<F16>(seed, (input, output), dim),
        dtype if dtype == BF16_DTYPE.identity() => product::<Bf16>(seed, (input, output), dim),
        _ => crate::ops::shared::scan::cumprod_vjp(seed, input, output, dim),
    }
}

fn product<E: ScanElement>(
    seed: &Tensor,
    (input, output): (&Tensor, &Tensor),
    dim: i64,
) -> Result<Tensor, TensorError> {
    let axis = reduced_axis(input.shape(), dim as isize)?;
    // ATen returns the seed directly for empty tensors and singleton scan axes, including 0/Inf.
    if input.numel() <= 1 || axis.extent == 1 {
        return Ok(seed.clone());
    }

    let seed_lease = Value::realize(seed.value())?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<E>(runtime, input.shape(), input.value().dtype())?;

    crate::ops::cumprod::kernels::lanes::launch::<E>(
        &crate::ops::cumprod::kernels::lanes::Product {
            seed: seed_lease.as_ptr(),
            input: input_lease.as_ptr(),
            output: output_lease.as_ptr(),
            destination: checked.allocation.as_mut_ptr(),
            seed_layout: seed.layout(),
            input_layout: input.layout(),
            output_layout: output.layout(),
            destination_layout: &checked.layout,
            axis: axis.axis,
            extent: axis.extent,
            rows: axis.rows,
            runtime,
        },
    );

    drop(output_lease);
    drop(input_lease);
    drop(seed_lease);

    Ok(publish_checked(runtime, checked))
}
