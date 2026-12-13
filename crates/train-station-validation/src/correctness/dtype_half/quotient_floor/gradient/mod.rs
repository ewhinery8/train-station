//! Present-zero seeded VJP expectations of F16/BF16 `div_floor`.
//!
//! PyTorch v2.14.0 `div.Tensor_mode` with a rounding mode returns `zeros_like(grad)` for each
//! floating operand's backward, in that operand's own dtype and shape, whatever the signed or
//! nonfinite cotangent and whatever the rounding of the forward quotient. The gradient rows
//! therefore share the independent present-zero states of the truncating quotient and differ only
//! in the forward result they carry: every F16/BF16 `div_floor` fixture of `scenarios` (including
//! the floor-specific large rows) with plain operands yields one row. A row the native ABI cannot
//! carry (I128/U128 operands, zero-stride divisor views) has no native forward value and keeps
//! the independent state alone. Pre-existing accumulation has no native observation: the native
//! accumulating run mode is bound to the `div_trunc` recipe, so the candidate pin (f04) and the
//! independent expectation own it.

use super::scenarios;
use crate::correctness::half_quotient::GradientScenario;

/// Every half `div_floor` fixture with plain operands and its independent gradients. This adds
/// no support-ledger obligation or runtime derivative claim.
pub fn gradient_scenarios() -> Vec<GradientScenario> {
    scenarios()
        .into_iter()
        .map(|row| {
            GradientScenario::half_row(row.name, row.half, row.fixture, (row.expected, row.native))
        })
        .filter(|row| !row.vjps().is_empty())
        .collect()
}

#[cfg(test)]
mod tests;
