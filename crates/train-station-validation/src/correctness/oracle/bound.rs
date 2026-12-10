//! Bound-ratio metric for reductions and contractions.

use crate::correctness::oracle::types::OracleStatus;

/// Machine epsilon for F32 unit roundoff `u`.
pub const F32_UNIT_ROUNDOFF: f64 = f32::EPSILON as f64 / 2.0;

/// Higham \(\gamma_d = d u / (1 - d u)\) when \(d u < 1\); otherwise invalid.
#[inline]
pub fn gamma_d(depth: u64) -> Option<f64> {
    if depth == 0 {
        return Some(0.0);
    }

    let product = depth as f64 * F32_UNIT_ROUNDOFF;
    if !product.is_finite() || product >= 1.0 {
        return None;
    }

    Some(product / (1.0 - product))
}

/// Sequential reduction depth \(n-1\). Sum and matmul use canonical depths instead.
#[inline]
pub const fn sequential_depth(n: usize) -> u64 {
    n.saturating_sub(1) as u64
}

/// Bound ratio \(|\hat y - y^\*| / (\gamma_d \cdot \Sigma)\).
///
/// Returns status with the ratio when the bound applies. Zero denominators,
/// overflow, invalid depth, and oracle uncertainty that can flip the verdict
/// become Fail or Inconclusive — never a silent pass.
pub fn bound_ratio(
    candidate: f64,
    oracle: f64,
    oracle_uncertainty: f64,
    abs_sum: f64,
    depth: u64,
) -> (OracleStatus, Option<f64>) {
    if candidate.is_nan() && oracle.is_nan() {
        return (OracleStatus::Pass, Some(0.0));
    }
    // Declared infinities (empty log-sum-exp) are an exact class. A finite
    // oracle against an infinite candidate remains a failure.
    if candidate.is_infinite()
        && oracle.is_infinite()
        && candidate.is_sign_positive() == oracle.is_sign_positive()
    {
        return (OracleStatus::Pass, Some(0.0));
    }
    if !candidate.is_finite() || !oracle.is_finite() {
        return (OracleStatus::Fail, None);
    }
    if !abs_sum.is_finite() || abs_sum < 0.0 {
        return (OracleStatus::Fail, None);
    }
    let Some(gamma) = gamma_d(depth) else {
        return (OracleStatus::Inconclusive, None);
    };

    let denom = gamma * abs_sum;
    let err = (candidate - oracle).abs();

    if denom == 0.0 {
        if err <= oracle_uncertainty {
            return (OracleStatus::Pass, Some(0.0));
        }
        if err > 0.0 {
            return (OracleStatus::Fail, None);
        }
        return (OracleStatus::Pass, Some(0.0));
    }

    if !denom.is_finite() {
        return (OracleStatus::Inconclusive, None);
    }

    let ratio = err / denom;
    let uncertainty_ratio = oracle_uncertainty / denom;

    if !ratio.is_finite() {
        return (OracleStatus::Fail, None);
    }

    // Certify only when uncertainty cannot change the ≤1 verdict.
    if ratio + uncertainty_ratio <= 1.0 {
        (OracleStatus::Pass, Some(ratio))
    } else if ratio - uncertainty_ratio > 1.0 {
        (OracleStatus::Fail, Some(ratio))
    } else {
        (OracleStatus::Inconclusive, Some(ratio))
    }
}

/// Score a vector of reduction/contraction outputs.
pub fn score_bound_ratios(
    candidates: &[f32],
    oracles: &[f64],
    uncertainties: &[f64],
    abs_sums: &[f64],
    depths: &[u64],
) -> (OracleStatus, f64) {
    if candidates.len() != oracles.len()
        || candidates.len() != uncertainties.len()
        || candidates.len() != abs_sums.len()
        || candidates.len() != depths.len()
    {
        return (OracleStatus::Fail, 0.0);
    }
    let mut worst = OracleStatus::Pass;
    let mut max_ratio = 0.0f64;

    for index in 0..candidates.len() {
        let (status, ratio) = bound_ratio(
            candidates[index] as f64,
            oracles[index],
            uncertainties[index],
            abs_sums[index],
            depths[index],
        );
        worst = worst.combine(status);
        if let Some(value) = ratio {
            max_ratio = max_ratio.max(value);
        }
    }

    (worst, max_ratio)
}

#[cfg(test)]
mod tests;
