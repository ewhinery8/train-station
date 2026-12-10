//! Planted-error detection: known faults must trip the matching metric.

#[cfg(test)]
use crate::correctness::oracle::types::SignedZeroRule;
#[cfg(test)]
use crate::correctness::oracle::ulp::ulp_distance;

/// 1-ULP perturbation of a finite F32 value.
#[cfg(test)]
pub fn perturb_one_ulp(value: f32) -> f32 {
    if !value.is_finite() || value == 0.0 {
        return f32::from_bits(1);
    }

    f32::from_bits(value.to_bits().wrapping_add(1))
}

/// Detect a 1-ULP planted error with the ULP metric.
#[cfg(test)]
pub fn detects_one_ulp_fault(truth: f32) -> bool {
    let faulty = perturb_one_ulp(truth);
    matches!(ulp_distance(faulty, truth, SignedZeroRule::Exact), Some(ulp) if ulp >= 1)
}

/// True when two F32 results differ at the bit level (order / invariance metric).
#[inline]
#[cfg(test)]
pub fn order_bits_differ(left: f32, right: f32) -> bool {
    left.to_bits() != right.to_bits()
}

/// Plant a reversed F32 accumulation versus sequential and require the order metric.
///
/// Uses `[1.0, -1.0, 1e-8]`: sequential fold yields `1e-8`, reverse yields `0.0`.
/// Detection is the bitwise order/invariance check, not a bound-ratio claim.
/// A within-`γ_{n-1}` residual is not reported as a bound failure (see unit test).
#[cfg(test)]
pub fn detects_reversed_reduction() -> bool {
    let values = [1.0f32, -1.0, 1e-8];
    let sequential = values.iter().fold(0.0f32, |acc, value| acc + *value);
    let reversed = values.iter().rev().fold(0.0f32, |acc, value| acc + *value);

    order_bits_differ(sequential, reversed)
}

/// Dropped FMA: `a*b + c` vs `a*b` then `+ c` when the fused form preserves −0.
#[cfg(test)]
pub fn detects_dropped_fma() -> bool {
    // Negative underflowed FMA: f32::from_bits(0x80000001).mul_add(0.5, 0.0) → −0.
    let multiplicand = f32::from_bits(0x8000_0001);
    let multiplier = 0.5f32;
    let addend = 0.0f32;
    let fused = multiplicand.mul_add(multiplier, addend);
    let dropped = {
        let product = multiplicand * multiplier;
        product + addend
    };

    // Planted error is using `dropped` when the contract requires `fused`.
    fused.is_sign_negative()
        && fused == 0.0
        && (dropped.is_sign_positive() || dropped != fused)
        && ulp_distance(dropped, fused, SignedZeroRule::Exact).is_none()
}

#[cfg(test)]
mod tests;
