//! F64 (and narrowed F32) comparison against the reference with policies fixed up front.
//!
//! Elementwise F64 operations and casts are IEEE operations: they must match LibTorch bit for
//! bit (NaN positions and infinity signs for the non-finite classes). Reductions differ in
//! summation order, so they get the F32 tolerance scaled by the precision ratio `2^-29`.

#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]

use super::{CheckStatus, ComparisonMetrics, ComparisonOutcome};
use crate::worker::{EncodedTensor, GradSlot};

/// Fixed comparison rule. Never expanded after a failure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WidePolicy {
    pub id: &'static str,
    pub rtol: f64,
    pub atol: f64,
    /// Compare NaN payload bits too (casts promise explicit payload rules).
    pub nan_payload: bool,
}

impl WidePolicy {
    /// Bit-exact finite results, NaN positions and infinity signs.
    pub(crate) const EXACT: Self = Self {
        id: "f64-exact",
        rtol: 0.0,
        atol: 0.0,
        nan_payload: false,
    };

    /// F64 exponential family: the F32 IEEE relative tolerance scaled by `2^-29` and an absolute
    /// floor of about 40 subnormal steps (see `ComparisonPolicy::F64_MATH`).
    pub(crate) const MATH: Self = Self {
        id: "f64-math",
        rtol: 1.3e-6 / 536_870_912.0,
        atol: 2e-322,
        nan_payload: false,
    };

    /// Bit-exact including NaN payloads (casts).
    pub(crate) const EXACT_PAYLOAD: Self = Self {
        id: "f64-exact-payload",
        rtol: 0.0,
        atol: 0.0,
        nan_payload: true,
    };

    /// The F32 IEEE tolerance (`1.3e-6`, `1e-5`) scaled by `2^-29` for F64 reductions.
    pub(crate) const REDUCTION: Self = Self {
        id: "f64-reduction",
        rtol: 1.3e-6 / 536_870_912.0,
        atol: 1e-5 / 536_870_912.0,
        nan_payload: false,
    };

    /// The F32 IEEE tolerance for an F32 gradient slot of a mixed operation.
    pub(crate) const NARROW_REDUCTION: Self = Self {
        id: "f32-ieee",
        rtol: 1.3e-6,
        atol: 1e-5,
        nan_payload: false,
    };
}

fn values_of(bytes: &[u8], narrow: bool) -> Vec<(f64, u64)> {
    if narrow {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let value = f32::from_le_bytes(*chunk);
                (f64::from(value), u64::from(value.to_bits()))
            })
            .collect()
    } else {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| {
                let value = f64::from_le_bytes(*chunk);
                (value, value.to_bits())
            })
            .collect()
    }
}

fn fail(reason: &str) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        reason: Some(reason.to_string()),
        metrics: None,
    }
}

/// Element pair rule: `Some(reason)` when the pair is a mismatch.
fn pair_mismatch(
    candidate: (f64, u64),
    reference: (f64, u64),
    policy: WidePolicy,
) -> Option<&'static str> {
    let ((c, c_bits), (r, r_bits)) = (candidate, reference);
    if c.is_nan() || r.is_nan() {
        if !(c.is_nan() && r.is_nan()) {
            return Some("nan locations differ");
        }
        return (policy.nan_payload && c_bits != r_bits).then_some("nan payload differs");
    }
    if c.is_infinite() || r.is_infinite() {
        return (c != r).then_some("infinity signs differ");
    }
    if c == 0.0 && r == 0.0 && c.is_sign_negative() != r.is_sign_negative() {
        return Some("signed zero mismatch");
    }

    let tolerance = policy.atol + policy.rtol * r.abs();
    ((c - r).abs() > tolerance).then_some("value mismatch")
}

/// Compare outputs ordinal by ordinal; `narrow` says the elements are F32.
pub(crate) fn compare_wide_values(
    candidate: &[EncodedTensor],
    reference: &[EncodedTensor],
    policy: WidePolicy,
    narrow: bool,
) -> ComparisonOutcome {
    if candidate.len() != reference.len() {
        return fail("output arity mismatch");
    }

    let mut max_abs: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    let mut sum_sq = 0.0f64;
    let mut mismatches = 0u64;
    let mut count = 0u64;
    let mut first = None;

    for (left, right) in candidate.iter().zip(reference) {
        if left.shape() != right.shape() {
            return fail("shape mismatch");
        }
        if left.bytes().len() != right.bytes().len() {
            return fail("value length mismatch");
        }

        let (left, right) = (
            values_of(left.bytes(), narrow),
            values_of(right.bytes(), narrow),
        );

        for (c, r) in left.into_iter().zip(right) {
            if let Some(reason) = pair_mismatch(c, r, policy) {
                mismatches += 1;
                first.get_or_insert(reason);
                continue;
            }

            if c.0.is_finite() && r.0.is_finite() {
                count += 1;
                let abs = (c.0 - r.0).abs();
                max_abs = max_abs.max(abs);
                max_rel = max_rel.max(abs / r.0.abs().max(1e-300));
                sum_sq += abs * abs;
            }
        }
    }

    let rms = if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    };

    ComparisonOutcome {
        status: if mismatches == 0 {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: first.map(str::to_string),
        metrics: Some(ComparisonMetrics {
            max_abs,
            max_rel,
            rms,
            mismatches,
        }),
    }
}

/// Compare gradient slots; `narrow[i]` says slot `i` stores F32. Unused stays distinct from zero.
pub(crate) fn compare_wide_grads(
    candidate: &[GradSlot],
    reference: &[GradSlot],
    policy_of: impl Fn(usize) -> (WidePolicy, bool),
) -> ComparisonOutcome {
    if candidate.len() != reference.len() {
        return fail("gradient arity mismatch");
    }

    let mut worst = ComparisonOutcome {
        status: CheckStatus::Pass,
        reason: None,
        metrics: None,
    };

    for (index, (left, right)) in candidate.iter().zip(reference).enumerate() {
        match (left, right) {
            (GradSlot::Unused, GradSlot::Unused) => {}
            (GradSlot::Defined(left), GradSlot::Defined(right)) => {
                let (policy, narrow) = policy_of(index);
                let outcome = compare_wide_values(
                    std::slice::from_ref(left),
                    std::slice::from_ref(right),
                    policy,
                    narrow,
                );

                if outcome.status != CheckStatus::Pass {
                    return outcome;
                }

                worst = outcome;
            }
            _ => return fail("unused versus defined gradient"),
        }
    }

    worst
}

#[cfg(test)]
mod tests;
