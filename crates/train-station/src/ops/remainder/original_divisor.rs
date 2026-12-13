//! Half floor remainder by a tracked rank-zero divisor of another dtype: the derivative sees the
//! divisor as given.

use super::Remainder;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::SavedAttributes;
use crate::ops::div_trunc::has_original_scalar_divisor;
use crate::ops::{CastMode, CastOptions};
use crate::tensor::Tensor;

/// Whether `dividend % divisor` is a half call whose derivative must read the divisor's original
/// value: a dimensioned half over a tracked rank-zero real divisor of another dtype (ATen's
/// `remainder` backward is `-grad * self.div(other, "floor")` on the unpromoted operands, whose
/// half `div_floor` reads a single-element divisor at its original value). Rank is tested first
/// so the ordinary call pays one comparison.
#[inline]
pub(super) fn applies(dividend: &Tensor, divisor: &Tensor) -> bool {
    divisor.rank() == 0
        && divisor.track().is_some()
        && crate::gradtrack::is_highball()
        && has_original_scalar_divisor(dividend, divisor)
}

/// The half remainder with the divisor converted to the half for the forward value (as the
/// promoted call does), recorded as one derivative node over the **original** operands so the
/// divisor cotangent divides by the divisor as given and returns in the divisor's dtype.
// Out of line: the call is rare, and inlining its casts would enlarge every `remainder` call.
#[inline(never)]
pub(super) fn remainder(dividend: &Tensor, divisor: &Tensor) -> Result<Tensor, TensorError> {
    let convert = CastOptions {
        mode: CastMode::Truncate,
    };
    let half_divisor = divisor.detach().cast_with(dividend.dtype(), convert)?;
    let mut output = dividend
        .detach()
        .apply_inputs(Remainder, &[&half_divisor])?;

    let descriptor = dividend
        .value()
        .runtime()
        .catalog()
        .operation_for::<Remainder>()
        .ok_or_else(|| TensorError::new(ErrorKind::Catalog, "operation is not registered"))?;

    if let Some(rule) = descriptor.differentiation() {
        crate::gradtrack::record_operation(
            (rule, SavedAttributes::Unit),
            &[dividend, divisor],
            std::slice::from_mut(&mut output),
        );
    }

    Ok(output)
}
