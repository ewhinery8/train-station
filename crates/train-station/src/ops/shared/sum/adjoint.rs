//! Broadcast-reduction adjoints. GradTrack keeps graph ownership; this writes gradients.

use crate::dtype::F64_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::adjoint::ternary::{DivRightGrad, ternary_vjp_dtyped};
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::canonical::{SumMap, SumToRequest, sum_to_pooled, sum_to_pooled_f64};
use crate::ops::shared::lane_ops::{LaneOps, canonical_nan};
use crate::ops::shared::lanes::Lanes;
use crate::tensor::Tensor;

/// Broadcast-reduction adjoint: sum `source` onto `target_shape`.
pub(crate) fn sum_to(source: &Tensor, target_shape: &[usize]) -> Result<Tensor, TensorError> {
    if source.shape() == target_shape {
        return Ok(source.detach());
    }

    if source.dtype().caps().complex {
        return crate::ops::shared::complex::map::sum_to(source, target_shape);
    }

    let leading = reduction_leading(source, target_shape)?;
    sum_to_mapped(source, target_shape, leading, SumMap::identity())
}

/// Broadcast-reduction adjoint with a negated contribution.
pub(crate) fn sum_to_neg(source: &Tensor, target_shape: &[usize]) -> Result<Tensor, TensorError> {
    if source.dtype().caps().complex {
        return crate::ops::shared::complex::map::sum_to(
            &crate::ops::shared::complex::map::apply(source, &[], 8)?,
            target_shape,
        );
    }

    if source.shape() == target_shape {
        return binary_vjp_dtyped(NegLeftBody, source, source);
    }

    let leading = reduction_leading(source, target_shape)?;
    sum_to_mapped(source, target_shape, leading, SumMap::negate())
}

/// Broadcast-reduction adjoint with `source * factor` contributions.
pub(crate) fn sum_to_mul(
    source: &Tensor,
    factor: &Tensor,
    target_shape: &[usize],
) -> Result<Tensor, TensorError> {
    if source.dtype().caps().complex {
        return crate::ops::shared::complex::map::sum_to(
            &crate::ops::shared::complex::map::apply(source, &[factor], 5)?,
            target_shape,
        );
    }

    if source.shape() == target_shape {
        // The host body path reads host memory: a device tensor always takes the operation.
        if source.device().identity() != crate::CPU_DEVICE
            || (source.dtype().identity() == crate::dtype::F32_DTYPE.identity()
                && source.numel() >= 1024)
        {
            return source.mul(factor);
        }

        return binary_vjp_dtyped(MulIeeeBody, source, factor);
    }

    let leading = reduction_leading(source, target_shape)?;

    if source.numel() == 0 || layout_numel(target_shape) == 0 {
        return zeros_like_dtype(source, target_shape);
    }

    require_cpu_reduction(source)?;
    let factor_lease = Value::realize(factor.value())?;

    let result = sum_to_mapped(
        source,
        target_shape,
        leading,
        SumMap::mul(factor, factor_lease.as_ptr()),
    );
    drop(factor_lease);
    result
}

/// Broadcast-reduction adjoint with IEEE `source / divisor` contributions.
pub(crate) fn sum_to_div(
    source: &Tensor,
    divisor: &Tensor,
    target_shape: &[usize],
) -> Result<Tensor, TensorError> {
    if source.dtype().caps().complex {
        return crate::ops::shared::complex::map::sum_to(
            &crate::ops::shared::complex::map::apply(source, &[divisor], 6)?,
            target_shape,
        );
    }

    if source.shape() == target_shape {
        return binary_vjp_dtyped(DivIeeeBody, source, divisor);
    }

    let leading = reduction_leading(source, target_shape)?;

    if source.numel() == 0 || layout_numel(target_shape) == 0 {
        return zeros_like_dtype(source, target_shape);
    }

    let divisor_lease = Value::realize(divisor.value())?;
    let result = sum_to_mapped(
        source,
        target_shape,
        leading,
        SumMap::div(divisor, divisor_lease.as_ptr()),
    );
    drop(divisor_lease);
    result
}

/// Broadcast-reduction right-div adjoint with the accepted IEEE evaluation order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sum_to_div_right(
    source: &Tensor,
    left: &Tensor,
    right: &Tensor,
    target_shape: &[usize],
) -> Result<Tensor, TensorError> {
    if source.dtype().caps().complex {
        return crate::ops::shared::complex::map::sum_to(
            &crate::ops::shared::complex::map::apply(source, &[left, right], 10)?,
            target_shape,
        );
    }

    if source.shape() == target_shape
        && left.shape() == target_shape
        && right.shape() == target_shape
    {
        // One pass: read seed, left, and right; write `(-seed) * ((left / right) / right)`.
        // A broadcast operand cannot use that packed same-rank walk.
        return ternary_vjp_dtyped(DivRightGrad, source, left, right);
    }

    let leading = reduction_leading(source, target_shape)?;

    if source.numel() == 0 || layout_numel(target_shape) == 0 {
        return zeros_like_dtype(source, target_shape);
    }

    let left_lease = Value::realize(left.value())?;
    let right_lease = Value::realize(right.value())?;
    let result = sum_to_mapped(
        source,
        target_shape,
        leading,
        SumMap::div_right(left, left_lease.as_ptr(), right, right_lease.as_ptr()),
    );
    drop(right_lease);
    drop(left_lease);
    result
}

/// Validate an unbroadcast target and return its number of leading reduction axes.
pub(crate) fn reduction_leading(
    source: &Tensor,
    target_shape: &[usize],
) -> Result<usize, TensorError> {
    if !crate::operation::shape::fits_target(target_shape, source.shape()) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "shapes are not a broadcast reduction",
        ));
    }
    Ok(source.rank() - target_shape.len())
}

/// Broadcast reductions run host kernels; a device source is rejected before any host access.
fn require_cpu_reduction(source: &Tensor) -> Result<(), TensorError> {
    if source.device().identity() != crate::CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "broadcast gradient reduction requires a CPU kernel",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sum_to_mapped(
    source: &Tensor,
    target_shape: &[usize],
    leading: usize,
    map: SumMap<'_>,
) -> Result<Tensor, TensorError> {
    if source.numel() == 0 || layout_numel(target_shape) == 0 {
        return zeros_like_dtype(source, target_shape);
    }

    require_cpu_reduction(source)?;
    let source_lease = Value::realize(source.value())?;
    let request = SumToRequest {
        source,
        source_pointer: source_lease.as_ptr(),
        target_shape,
        leading,
        map,
    };

    let reduced = if source.dtype().identity() == F64_DTYPE.identity() {
        sum_to_pooled_f64(request)
    } else if crate::ops::shared::half_reduce::is_half(source.dtype().identity()) {
        crate::ops::shared::canonical::sum_to_half(request)
    } else {
        sum_to_pooled(request)
    };
    drop(source_lease);
    reduced
}

/// Zeros of the source dtype for an empty reduction.
fn zeros_like_dtype(source: &Tensor, target_shape: &[usize]) -> Result<Tensor, TensorError> {
    crate::gradtrack::zeros_like_shape(source, target_shape)
}

#[derive(Clone, Copy)]
struct MulIeeeBody;

impl BinaryBody for MulIeeeBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        multiply(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        multiply(left, right)
    }
}

/// The forward `mul` formula, so a gradient's NaN bits follow the same canonical rule.
#[inline(always)]
fn multiply<L: LaneOps>(left: L, right: L) -> L {
    canonical_nan((left, right), left.mul(right))
}

#[derive(Clone, Copy)]
struct DivIeeeBody;

impl BinaryBody for DivIeeeBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        divide(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, right: L) -> L {
        divide(left, right)
    }
}

#[inline(always)]
fn divide<L: LaneOps>(left: L, right: L) -> L {
    left.div(right)
}

#[derive(Clone, Copy)]
struct NegLeftBody;

impl BinaryBody for NegLeftBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, _right: L) -> L {
        negate(left)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64>>(self, left: L, _right: L) -> L {
        negate(left)
    }
}

#[inline(always)]
fn negate<L: LaneOps>(value: L) -> L {
    value.neg()
}

pub(crate) fn layout_numel(shape: &[usize]) -> usize {
    if shape.is_empty() {
        1
    } else if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}
