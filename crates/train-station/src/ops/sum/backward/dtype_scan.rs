//! Complex reverse cumsum retains F64 components between published gradient elements.

use crate::TensorError;
use crate::dtype::{C128, Complex, NumericKind};
use crate::execution::Value;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::axis_rows::reduced_axis;
use crate::tensor::Tensor;

use crate::ops::sum::kernels::dtype_load::{ConvertedRow, Mapping, store};
use crate::ops::sum::kernels::dtyped::Request;

pub(in crate::ops::sum) fn reverse_complex_cumsum<C: Complex>(
    request: &Request,
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<C>(runtime, seed.shape(), seed.value().dtype())?;

    if checked.layout.numel() == 0 {
        return Ok(publish_checked(runtime, checked));
    }

    let axis = reduced_axis(seed.shape(), request.dim())?;
    if axis.extent == 1 {
        return Ok(seed.clone());
    }

    let lease = Value::realize(seed.value())?;
    let kind = NumericKind::from_identity(request.dtype).expect("complex cotangent");

    for row in 0..axis.rows {
        let mapping = Mapping::Axis {
            axis: axis.axis,
            row,
            extent: axis.extent,
        };
        let mut seeds = ConvertedRow::<C>::new((lease.as_ptr(), seed.layout(), kind), mapping);
        let mut carry = C128::new(0.0, 0.0);
        for index in (0..axis.extent).rev() {
            let (real, imaginary) = seeds.read(index).parts();
            carry += C128::new(real, imaginary);
            store(
                checked.allocation.as_mut_ptr(),
                mapping.offset(&checked.layout, index),
                C::from_parts(carry.re, carry.im),
            );
        }
    }

    Ok(publish_checked(runtime, checked))
}
