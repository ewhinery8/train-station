//! Sign-magnitude ULP distance between F32 bit patterns.

use crate::correctness::oracle::types::{FloatClass, OracleStatus, SignedZeroRule};

/// Class of one F32 value for oracle matching.
#[inline]
pub fn float_class(value: f32) -> FloatClass {
    if value.is_nan() {
        FloatClass::Nan
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            FloatClass::PosInf
        } else {
            FloatClass::NegInf
        }
    } else if value == 0.0 {
        if value.is_sign_positive() {
            FloatClass::PosZero
        } else {
            FloatClass::NegZero
        }
    } else if value.is_sign_positive() {
        FloatClass::PosFinite
    } else {
        FloatClass::NegFinite
    }
}

/// Sign-magnitude integer distance; `None` when classes differ under policy.
pub fn ulp_distance(candidate: f32, reference: f32, zeros: SignedZeroRule) -> Option<u32> {
    let left = float_class(candidate);
    let right = float_class(reference);

    if left == FloatClass::Nan && right == FloatClass::Nan {
        return Some(0);
    }

    if left != right {
        if zeros == SignedZeroRule::Ignore
            && matches!(
                (left, right),
                (FloatClass::PosZero, FloatClass::NegZero)
                    | (FloatClass::NegZero, FloatClass::PosZero)
            )
        {
            return Some(0);
        }
        return None;
    }

    if matches!(left, FloatClass::PosInf | FloatClass::NegInf) {
        return Some(0);
    }

    Some(sign_magnitude_distance(
        candidate.to_bits(),
        reference.to_bits(),
    ))
}

#[inline]
fn sign_magnitude_distance(left: u32, right: u32) -> u32 {
    let a_sm = to_sign_magnitude(left);
    let b_sm = to_sign_magnitude(right);
    a_sm.abs_diff(b_sm)
}

#[inline]
fn to_sign_magnitude(bits: u32) -> i32 {
    let signed = bits as i32;
    if signed < 0 {
        i32::MIN - signed
    } else {
        signed
    }
}

/// Aggregate ULP histogram buckets: 0, 1, 2, ≤4, >4.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct UlpHistogram {
    pub exact: u64,
    pub one: u64,
    pub two: u64,
    pub up_to_four: u64,
    pub above_four: u64,
}

impl UlpHistogram {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            exact: 0,
            one: 0,
            two: 0,
            up_to_four: 0,
            above_four: 0,
        }
    }

    #[inline]
    pub fn record(&mut self, ulp: u32) {
        match ulp {
            0 => self.exact += 1,
            1 => self.one += 1,
            2 => self.two += 1,
            3 | 4 => self.up_to_four += 1,
            _ => self.above_four += 1,
        }
    }

    #[inline]
    pub const fn total(self) -> u64 {
        self.exact + self.one + self.two + self.up_to_four + self.above_four
    }
}

/// Score packed F32 buffers against `f32(y*)` with a max allowed ULP.
pub fn score_ulp(
    candidate: &[f32],
    oracle_f64: &[f64],
    zeros: SignedZeroRule,
    max_allowed: u32,
) -> (OracleStatus, u32, UlpHistogram) {
    assert_eq!(candidate.len(), oracle_f64.len());

    let mut hist = UlpHistogram::empty();
    let mut max_ulp = 0u32;
    let mut class_mismatch = false;

    for (cand, star) in candidate.iter().zip(oracle_f64) {
        let rounded = *star as f32;
        match ulp_distance(*cand, rounded, zeros) {
            Some(ulp) => {
                hist.record(ulp);
                max_ulp = max_ulp.max(ulp);
            }
            None => {
                class_mismatch = true;
                hist.record(u32::MAX);
                max_ulp = u32::MAX;
            }
        }
    }

    let status = if class_mismatch {
        OracleStatus::Fail
    } else if max_ulp <= max_allowed {
        OracleStatus::Pass
    } else {
        OracleStatus::Fail
    };

    (status, max_ulp, hist)
}

/// Exact class match for Bool / comparison outputs (`0` / `1` bytes).
pub fn score_exact_class(candidate: &[u8], expected: &[u8]) -> (OracleStatus, u32, UlpHistogram) {
    assert_eq!(candidate.len(), expected.len());

    let mut hist = UlpHistogram::empty();
    let mut mismatches = 0u32;

    for (cand, expect) in candidate.iter().zip(expected) {
        if cand == expect {
            hist.record(0);
        } else {
            mismatches += 1;
            hist.record(u32::MAX);
        }
    }

    let status = if mismatches == 0 {
        OracleStatus::Pass
    } else {
        OracleStatus::Fail
    };

    (status, mismatches, hist)
}

#[cfg(test)]
mod tests;
