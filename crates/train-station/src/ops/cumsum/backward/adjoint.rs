//! Reverse scans retain F64 or F32 carries and round only the published gradient.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::ops::cumsum::scan::ScanElement;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::axis_rows::reduced_axis;
use crate::ops::shared::complex;
use crate::ops::shared::int::dispatch::IntLane;
use crate::tensor::Tensor;

pub(in crate::ops::cumsum) fn reverse_cumsum(
    seed: &Tensor,
    dim: i64,
) -> Result<Tensor, TensorError> {
    let dtype = seed.dtype().identity();
    if complex::dtype(dtype).is_some() {
        return crate::ops::cumsum::backward::complex_grad::reverse(seed, dim);
    }
    if IntLane::of(dtype).is_some() {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "integer and bool scans have no gradient",
        ));
    }
    match dtype {
        dtype if dtype == F64_DTYPE.identity() => reverse::<f64>(seed, dim),
        dtype if dtype == F16_DTYPE.identity() => reverse::<F16>(seed, dim),
        dtype if dtype == BF16_DTYPE.identity() => reverse::<Bf16>(seed, dim),
        _ => crate::ops::shared::scan::reverse_cumsum(seed, dim),
    }
}

fn reverse<E: ScanElement>(seed: &Tensor, dim: i64) -> Result<Tensor, TensorError> {
    let axis = reduced_axis(seed.shape(), dim as isize)?;
    if seed.numel() <= 1 || axis.extent == 1 {
        return Ok(seed.clone());
    }
    let lease = Value::realize(seed.value())?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<E>(runtime, seed.shape(), seed.value().dtype())?;

    if seed.numel() != 0 {
        crate::ops::cumsum::reverse::launch::<E>(&crate::ops::cumsum::reverse::Reverse {
            source: lease.as_ptr(),
            destination: checked.allocation.as_mut_ptr(),
            source_layout: seed.layout(),
            destination_layout: &checked.layout,
            axis: axis.axis,
            extent: axis.extent,
            rows: axis.rows,
            runtime,
        });
    }

    drop(lease);
    Ok(publish_checked(runtime, checked))
}
