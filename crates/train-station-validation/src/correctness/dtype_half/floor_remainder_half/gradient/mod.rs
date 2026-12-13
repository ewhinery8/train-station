//! Independent seeded VJP expectations of F16/BF16 floor `remainder`.
//!
//! PyTorch v2.14.0 `tools/autograd/derivatives.yaml` gives `remainder.Tensor` the formulas
//! `self: grad` and `other: -grad * self.div(other, "floor")`. For a half result the dividend
//! receives the half seed itself and the divisor receives the half product of the exactly negated
//! seed with the half `div_floor` quotient of the saved operands, which follows the divisor-layout
//! class of the half `div_floor` oracle (the F32 body with the divisor's original value for a
//! single-element divisor, every step rounded to half otherwise). A broadcast operand receives the
//! half sum over the broadcast result positions and the engine casts each gradient to its
//! operand's dtype. Unlike `div_floor`, whose derivative is a present zero, the divisor gradient
//! here is nonzero: a zero divisor gives an infinite or NaN quotient and the product with a zero,
//! infinite or NaN seed follows IEEE.
//!
//! Every fixture of the half `remainder` oracle with plain operands yields one row with two
//! seeds, signed finite and nonfinite. The divisor quotient is the independent `div_floor`
//! expectation of the same operands and the native quotient is the one observed at d06f/d06h
//! (absent for I128/U128 operands and for a zero-stride divisor view that the native harness
//! materializes, whose rows keep the independent expectation alone). Pre-existing accumulation has
//! no native observation here (the native accumulating run mode is bound to the `div_trunc`
//! recipe), so [`accumulated`] states it independently for the candidate pin.

use super::{Scenario, narrowed, scenario as forward};
use crate::Fixture;
use crate::correctness::dtype_half::equality::{encoding, is_float, number};
use crate::correctness::dtype_half::fmod::{
    Cotangent, SIGNED_SEED, SPECIAL_SEED, Vjp, gradient_slots, half_values, is_plain, reduced,
};
use crate::correctness::dtype_half::quotient_floor::{Scenario as Division, scenario as division};
use crate::correctness::half_quotient::{Spec, existing_gradient};
use crate::correctness::oracle::broadcast_shape;
use crate::worker::EncodedTensor;

/// One half `remainder` fixture with plain operands and its independent seeded gradients.
#[derive(Clone, Debug)]
pub struct GradientScenario {
    /// The forward fixture and its independent and native expectations.
    pub forward: Scenario,
    /// The half `div_floor` quotient the divisor gradient composes, with its divisor class.
    pub division: Division,
    /// Seeded VJPs, one per seed.
    pub vjps: Vec<Vjp>,
}

impl GradientScenario {
    /// The fixture of the operands.
    pub const fn fixture(&self) -> &Fixture {
        &self.forward.fixture
    }

    /// The operand slots that can request a gradient, as a bit mask (dividend 1, divisor 2).
    pub fn gradient_slots(&self) -> u8 {
        gradient_slots(&self.forward.fixture)
    }
}

/// `-seed * quotient`, the half product of the exactly negated seed and the half quotient: both
/// are half values, so their product is exact in `f64` and rounds once to the half.
pub(super) fn composed(half: &str, seed: &[f64], quotient: &[f64]) -> Vec<f64> {
    seed.iter()
        .zip(quotient)
        .map(|(&seed, &quotient)| narrowed(half, -seed * quotient))
        .collect()
}

/// The cotangents of one seed over the broadcast of `spec`'s operands.
fn vjp(spec: &Spec, division: &Division, seed_name: &'static str, pattern: &[f64]) -> Vjp {
    let half = division.half;
    let shapes = spec.shapes();
    let result_shape = broadcast_shape(&shapes);
    let seed = super::super::equality::Operand::new(half, &result_shape, pattern);
    let seed_values = half_values(half, &EncodedTensor::new(Vec::new(), seed.bytes.clone()));
    let wide = spec.has_wide_integer();
    let quotient = |tensor: &EncodedTensor| {
        let products = composed(half, &seed_values, &half_values(half, tensor));

        reduced(half, &spec.right, 1, (&shapes, &products))
    };

    Vjp {
        seed_name,
        seed: EncodedTensor::new(
            result_shape.iter().map(|&dim| dim as u64).collect(),
            seed.bytes,
        ),
        dividend: is_float(spec.left.dtype).then(|| {
            let expected = reduced(half, &spec.left, 0, (&shapes, &seed_values));

            Cotangent {
                dtype: spec.left.dtype,
                native: (!wide).then(|| expected.clone()),
                expected,
            }
        }),
        divisor: is_float(spec.right.dtype).then(|| Cotangent {
            dtype: spec.right.dtype,
            expected: quotient(&division.expected),
            native: division.native.as_ref().map(quotient),
        }),
    }
}

/// The gradient row of one operand specification; `None` for a fixture with a view operand.
fn row(spec: &Spec) -> Option<GradientScenario> {
    if !is_plain(&spec.fixture) {
        return None;
    }

    let division = division(spec);

    Some(GradientScenario {
        vjps: vec![
            vjp(spec, &division, "signed", &SIGNED_SEED),
            vjp(spec, &division, "special", &SPECIAL_SEED),
        ],
        forward: forward(spec),
        division,
    })
}

/// Every half `remainder` fixture with plain operands and its independent gradients. This adds no
/// support-ledger obligation or runtime derivative claim.
pub fn gradient_scenarios() -> Vec<GradientScenario> {
    super::specs().iter().filter_map(row).collect()
}

/// The accumulated gradient of `cotangent` over the finite nonuniform pre-existing gradient of
/// [`existing_gradient`]: one addition rounded in the operand's own dtype.
pub fn accumulated(cotangent: &Cotangent) -> EncodedTensor {
    let existing = existing_gradient(cotangent);
    let element = match cotangent.dtype {
        "f16" | "bf16" => 2,
        "f32" => 4,
        _ => 8,
    };
    let bytes = existing
        .bytes()
        .chunks_exact(element)
        .zip(cotangent.expected.bytes().chunks_exact(element))
        .flat_map(|(old, new)| {
            encoding(
                cotangent.dtype,
                number(cotangent.dtype, old) + number(cotangent.dtype, new),
            )
        })
        .collect();

    EncodedTensor::new(existing.shape().to_vec(), bytes)
}

#[cfg(test)]
mod tests;
