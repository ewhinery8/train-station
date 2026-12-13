//! Half `mul` and true `div` by a single-element second operand of another dtype.
//!
//! ATen's half kernels read such an operand's original value (`original_scalar_value`), not its
//! rounding to the half, so the call runs in F32 on the widened first operand and the half rounds
//! the result once. Every other operand layout takes the ordinary promoted call.
//!
//! The derivative is recorded as one node over the **original** operands, so the saved operands
//! differ in dtype (an ordinary call promotes both to one dtype before saving). The seed times
//! the factor, or its quotient parts, then rounds to the half before the reduction, as ATen's
//! `mul_tensor_backward` and `div_tensor_*_backward` do, and each gradient takes its operand's
//! dtype.

use crate::dtype::{BF16_DTYPE, DtypeIdentity, F16_DTYPE, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::SavedAttributes;
use crate::operation::{Operation, Promotion};
use crate::ops::shared::sum::adjoint::sum_to;
use crate::ops::{CastMode, CastOptions};
use crate::tensor::Tensor;

/// A binary tensor operation as its method.
pub(crate) type BinaryCall = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

/// Whether `first` is a half and `second` another dtype laid out as a single element (one
/// element, or every extent above one at stride zero: ATen's `TensorIterator::is_scalar`).
///
/// Only the necessary conditions; [`result_in_first_dtype`] settles the rest.
#[inline]
pub(crate) fn applies(first: &Tensor, second: &Tensor) -> bool {
    let own = first.dtype().identity();
    (own == F16_DTYPE.identity() || own == BF16_DTYPE.identity())
        && own != second.dtype().identity()
        && is_single_element(second)
}

#[inline]
fn is_single_element(tensor: &Tensor) -> bool {
    let layout = tensor.layout();
    layout.numel() <= 1
        || layout
            .shape()
            .iter()
            .zip(layout.byte_strides())
            .all(|(&extent, &stride)| extent == 1 || stride == 0)
}

/// Whether the catalog's `result_type` of the pair is the first operand's half, which excludes a
/// complex second operand and a dimensioned `F32`/`F64` one.
pub(crate) fn result_in_first_dtype(first: &Tensor, second: &Tensor, promotion: Promotion) -> bool {
    let own = first.dtype().identity();
    first.value().runtime().catalog().result_dtype(
        promotion,
        [
            (own, first.rank() == 0),
            (second.dtype().identity(), second.rank() == 0),
        ],
    ) == Some(own)
}

/// The half call over the F32 values of both operands, rounded to the first operand's half once,
/// or `None` when the pair does not result in that half.
///
/// The call runs detached; a tracked operand then records the result as one node of `O` over the
/// original operands, so the first operand's cotangent is the seed times the factor rounded once
/// to the half and the factor's is reduced in the half, as ATen gives.
// Out of line: the call is rare, and inlining its casts would enlarge every `mul` and `div` call.
#[inline(never)]
pub(crate) fn evaluate<O: Operation>(
    first: &Tensor,
    second: &Tensor,
    operation: BinaryCall,
) -> Result<Option<Tensor>, TensorError> {
    if !result_in_first_dtype(first, second, O::PROMOTION) {
        return Ok(None);
    }
    let convert = CastOptions {
        mode: CastMode::Truncate,
    };
    let wide = first.detach().cast_with(&F32_DTYPE, convert)?;
    let factor = second.detach().cast_with(&F32_DTYPE, convert)?;
    let mut output = operation(&wide, &factor)?.cast_with(first.dtype(), convert)?;
    record::<O>(first, second, &mut output)?;

    Ok(Some(output))
}

/// The ordinary promoted call of a single-element non-half **first** operand and a half second
/// operand, or `None` when the pair does not result in that half.
///
/// The forward value keeps the converted first operand, as ATen's `mul_kernel` reads only the
/// second operand's original value. The derivative still reads the first operand's original
/// value, because ATen's `mul_tensor_backward` is `grad * self` whose second operand is `self`.
/// So a tracked operand records the result as one node of `O` over the original operands, the
/// same node [`evaluate`] records.
// Out of line for the same reason as `evaluate`: the call is rare.
#[inline(never)]
pub(crate) fn evaluate_leading<O: Operation>(
    first: &Tensor,
    second: &Tensor,
    operation: BinaryCall,
) -> Result<Option<Tensor>, TensorError> {
    if !result_in_first_dtype(second, first, O::PROMOTION) {
        return Ok(None);
    }
    let mut output = operation(&first.detach(), &second.detach())?;
    record::<O>(first, second, &mut output)?;

    Ok(Some(output))
}

/// Records `output` as one node of `O` over the original operands when either is tracked.
fn record<O: Operation>(
    first: &Tensor,
    second: &Tensor,
    output: &mut Tensor,
) -> Result<(), TensorError> {
    if first.track().is_none() && second.track().is_none() {
        return Ok(());
    }
    let descriptor = first
        .value()
        .runtime()
        .catalog()
        .operation_for::<O>()
        .ok_or_else(|| TensorError::new(ErrorKind::Catalog, "operation is not registered"))?;
    if let Some(rule) = descriptor.differentiation() {
        crate::gradtrack::record_operation(
            (rule, SavedAttributes::Unit),
            &[first, second],
            std::slice::from_mut(output),
        );
    }

    Ok(())
}

/// Whether two saved operands are an original-scalar pair, not the operands of an ordinary call.
#[inline]
pub(crate) fn is_pair(first: DtypeIdentity, second: DtypeIdentity) -> bool {
    first != second
}

/// A cotangent part reduced onto its operand's shape in the part's dtype, then given the
/// operand's dtype (ATen's engine casts every gradient to its input's dtype).
pub(crate) fn reduce(
    part: &Tensor,
    shape: &[usize],
    operand: DtypeIdentity,
) -> Result<Tensor, TensorError> {
    in_operand_dtype(sum_to(part, shape)?, operand)
}

/// `reduced` in the operand's dtype, cast only when the two differ.
pub(crate) fn in_operand_dtype(
    reduced: Tensor,
    operand: DtypeIdentity,
) -> Result<Tensor, TensorError> {
    if reduced.dtype().identity() == operand {
        return Ok(reduced);
    }
    let catalog = reduced.value().runtime().catalog();
    let dtype = catalog
        .lookup_dtype(operand)
        .and_then(|id| catalog.dtype(id))
        .ok_or_else(|| TensorError::new(ErrorKind::Catalog, "operand dtype is not installed"))?;
    reduced.cast(dtype)
}
