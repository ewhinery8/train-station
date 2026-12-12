//! Where LibTorch 2.14 differs from the F32 attention exclusion contract.
//!
//! The contract (`Tensor::scaled_dot_product_attention_with` in
//! `crates/train-station/src/ops/scaled_dot_product_attention/mod.rs`, and the masks section
//! of `docs/numerics.md`): an excluded pair (a clear Boolean element, a float element of
//! exactly negative infinity, a causal future key) takes no part in its row, a row with no
//! pair that takes part is zero forward and backward, and zeros publish as `+0.0`. LibTorch
//! adds negative infinity and multiplies the zero probability, so an excluded nonfinite
//! operand gives NaN and an excluded pair's product can give `-0.0`.
//!
//! In the scenarios below, every element the contract fixes at `+0.0` by exclusion must hold
//! a zero or, when a query, key or value element is not finite, NaN in LibTorch's result; the
//! candidate is then compared with `+0.0` there under the unchanged strict policy. Every
//! other element is compared with LibTorch as is, and the interval oracle independently
//! judges every element.

use crate::correctness::execute::accuracy::logical_from_fixture_bytes;
use crate::correctness::oracle::training_attention::exclusion_zeros;
use crate::correctness::{
    CheckStatus, ComparisonOutcome, ComparisonPolicy, EquivalenceKind, ObligationKind, SeedCase,
    compare_grads, compare_values,
};
use crate::worker::{EncodedTensor, GradSlot};

pub(in crate::correctness) const DECISION: &str = "DIV-attention-exclusion";

/// The evidence line of a comparison judged under this decision.
pub(in crate::correctness) const EVIDENCE: &str = "DIV-attention-exclusion \
    exclusion_fixed_elements=+0_against_the_documented_contract \
    libtorch_checked_for_zero_or_nan_there=true\n";

/// Scenarios and derivative orders whose LibTorch result shows the difference.
const SCENARIOS: &[(&str, u32)] = &[
    ("masked_infinite_values", 0),
    ("masked_infinite_values", 1),
    ("float_mask_negative_infinity_pattern", 1),
    ("float_mask_row_negative_infinity", 1),
    ("float_mask_all_negative_infinity", 1),
];

fn diverges(family: &str, scenario: &str, order: u32) -> bool {
    family == "scaled_dot_product_attention" && SCENARIOS.contains(&(scenario, order))
}

/// The mapping class of one attention scenario and derivative order.
pub(in crate::correctness) fn equivalence(
    family: &str,
    scenario: &str,
    order: u32,
) -> EquivalenceKind {
    if diverges(family, scenario, order) {
        EquivalenceKind::WorkspaceDivergence
    } else {
        EquivalenceKind::Direct
    }
}

/// The ledger obligation of one stateless-training case.
pub(in crate::correctness) fn obligation(case: &SeedCase) -> ObligationKind {
    if diverges(&case.family, &case.scenario, case.derivative_order) {
        ObligationKind::WorkspaceDivergence
    } else {
        ObligationKind::SupportedDomain
    }
}

/// Whether a case is classified under this decision.
pub(in crate::correctness) fn applies(case: &SeedCase) -> bool {
    case.equivalence == EquivalenceKind::WorkspaceDivergence.as_str()
        && diverges(&case.family, &case.scenario, case.derivative_order)
}

/// The elements of one case that exclusion fixes at `+0.0`.
struct Zeros {
    output: Vec<bool>,
    /// One flag vector per input gradient.
    gradients: Vec<Vec<bool>>,
    /// Whether a query, key or value element is not finite, so LibTorch may form NaN.
    nonfinite: bool,
}

fn zeros(case: &SeedCase) -> Result<Zeros, String> {
    let (inputs, shapes) =
        logical_from_fixture_bytes(&case.fixture).map_err(|error| error.to_string())?;
    let (output, gradients) = exclusion_zeros((&inputs, &shapes), &case.attributes)
        .ok_or_else(|| format!("{DECISION}: the case has no exclusion geometry"))?;
    let nonfinite = inputs[..3].iter().flatten().any(|value| !value.is_finite());

    Ok(Zeros {
        output,
        gradients,
        nonfinite,
    })
}

/// One LibTorch tensor with its exclusion-fixed elements set to `+0.0`, after checking that
/// each of them holds what the documented difference allows.
fn fixed(tensor: &EncodedTensor, flags: &[bool], nonfinite: bool) -> Result<EncodedTensor, String> {
    let (elements, rest) = tensor.bytes().as_chunks::<4>();
    if !rest.is_empty() || elements.len() != flags.len() {
        return Err(format!(
            "{DECISION}: LibTorch result does not match the case shape"
        ));
    }

    let mut bytes = Vec::with_capacity(tensor.bytes().len());
    for (index, (&element, &zero)) in elements.iter().zip(flags).enumerate() {
        let value = f32::from_le_bytes(element);
        if !zero {
            bytes.extend_from_slice(&element);
            continue;
        }

        if value != 0.0 && !(value.is_nan() && nonfinite) {
            return Err(format!(
                "{DECISION}: LibTorch element {index} is {value:e} where exclusion fixes +0"
            ));
        }

        bytes.extend_from_slice(&0.0f32.to_le_bytes());
    }

    Ok(EncodedTensor::new(tensor.shape().to_vec(), bytes))
}

/// The forward-value comparison of a classified case: the candidate against LibTorch's
/// outputs with the exclusion-fixed elements set to `+0.0`.
pub(in crate::correctness) fn compare_outputs(
    case: &SeedCase,
    (candidate, reference): (&[EncodedTensor], &[EncodedTensor]),
    policy: ComparisonPolicy,
) -> ComparisonOutcome {
    let expected = zeros(case).and_then(|zeros| match reference {
        [tensor] => Ok(vec![fixed(tensor, &zeros.output, zeros.nonfinite)?]),
        _ => Err(format!(
            "{DECISION}: LibTorch returned {} outputs",
            reference.len()
        )),
    });

    match expected {
        Ok(expected) => compare_values(candidate, &expected, policy),
        Err(reason) => refused(reason),
    }
}

/// The VJP comparison of a classified case: the candidate against LibTorch's input gradients
/// with the exclusion-fixed elements set to `+0.0`.
pub(in crate::correctness) fn compare_gradients(
    case: &SeedCase,
    (candidate, reference): (&[GradSlot], &[GradSlot]),
    policy: ComparisonPolicy,
) -> ComparisonOutcome {
    let expected = zeros(case).and_then(|zeros| {
        if reference.len() != zeros.gradients.len() {
            return Err(format!(
                "{DECISION}: LibTorch returned {} gradients",
                reference.len()
            ));
        }

        reference
            .iter()
            .zip(&zeros.gradients)
            .map(|(slot, flags)| match slot {
                GradSlot::Defined(tensor) => {
                    Ok(GradSlot::Defined(fixed(tensor, flags, zeros.nonfinite)?))
                }
                GradSlot::Unused => Ok(GradSlot::Unused),
            })
            .collect::<Result<Vec<_>, String>>()
    });

    match expected {
        Ok(expected) => compare_grads(candidate, &expected, policy),
        Err(reason) => refused(reason),
    }
}

fn refused(reason: String) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        reason: Some(reason),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
