//! Score candidate F64 (or narrowed F32) elements against `Target`s.

use super::f64_targets::{NonFinite, Target, non_finite};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::types::{
    AccuracyReport, AccuracyReportBuilder, CanonicalKind, OracleStatus, ScoreKind,
};
use crate::correctness::oracle::ulp::UlpHistogram;

/// Unit roundoff of F64 (`2^-53`) and of F32 (`2^-24`).
const U64: f64 = f64::EPSILON / 2.0;
const U32: f64 = f32::EPSILON as f64 / 2.0;

/// Higham `gamma_d` for F64; `None` when `d * u >= 1`.
pub(crate) fn gamma_f64(depth: u64) -> Option<f64> {
    if depth == 0 {
        return Some(0.0);
    }

    let product = depth as f64 * U64;
    if !product.is_finite() || product >= 1.0 {
        return None;
    }

    Some(product / (1.0 - product))
}

/// Higham `gamma_d` for F32.
pub(crate) fn gamma_f32(depth: u64) -> Option<f64> {
    if depth == 0 {
        return Some(0.0);
    }

    let product = depth as f64 * U32;
    if !product.is_finite() || product >= 1.0 {
        return None;
    }

    Some(product / (1.0 - product))
}

/// Aggregate verdict of one output tensor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TargetScore {
    pub status: OracleStatus,
    pub bounded: bool,
    pub max_ulp: u32,
    pub max_ratio: Option<f64>,
    pub histogram: UlpHistogram,
    pub reason: Option<String>,
}

impl TargetScore {
    /// The accuracy row for this score.
    pub(crate) fn report(&self) -> AccuracyReport {
        AccuracyReportBuilder {
            status: self.status,
            score_kind: if self.bounded {
                ScoreKind::BoundRatio
            } else {
                ScoreKind::Ulp
            },
            canonical_kind: CanonicalKind::Canonical,
            max_ulp: (!self.bounded).then_some(self.max_ulp),
            ulp_histogram: (!self.bounded).then_some(self.histogram),
            bound_ratio_max: self.max_ratio,
            reason: self.reason.clone(),
            exactness: "f64-double-double",
        }
        .finish()
    }

    /// Fold the verdict of element `index` into the histogram, the maxima and the first reason.
    fn record(&mut self, index: usize, verdict: Result<(u32, Option<f64>), (&'static str, u32)>) {
        match verdict {
            Ok((ulp, ratio)) => {
                self.histogram.record(ulp);
                self.max_ulp = self.max_ulp.max(ulp);
                if let Some(ratio) = ratio {
                    self.max_ratio = Some(self.max_ratio.map_or(ratio, |kept| kept.max(ratio)));
                }
            }
            Err((reason, ulp)) => {
                self.histogram.record(ulp);
                self.max_ulp = self.max_ulp.max(ulp);
                if self.status == OracleStatus::Pass {
                    self.status = OracleStatus::Fail;
                    self.reason = Some(format!("element {index}: {reason}"));
                }
            }
        }
    }
}

/// Sign-magnitude distance between two F64 bit patterns, saturated to `u32`.
pub(super) fn ulp_f64(left: f64, right: f64) -> u32 {
    fn ordered(bits: u64) -> i128 {
        let magnitude = i128::from(bits & !(1 << 63));
        if bits >> 63 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    u32::try_from(ordered(left.to_bits()).abs_diff(ordered(right.to_bits()))).unwrap_or(u32::MAX)
}

fn ulp_f32(left: f32, right: f32) -> u32 {
    fn ordered(bits: u32) -> i64 {
        let magnitude = i64::from(bits & !(1 << 31));
        if bits >> 31 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    u32::try_from(ordered(left.to_bits()).abs_diff(ordered(right.to_bits()))).unwrap_or(u32::MAX)
}

/// True when `candidate` is the round-to-nearest-even F32 of `x` (zero signs and overflow included).
pub(crate) fn narrow_ok(x: f64, candidate: f32) -> bool {
    if x.is_nan() {
        return candidate.is_nan();
    }
    if candidate.is_nan() {
        return false;
    }

    // Overflow: values at or above `f32::MAX + half an ulp` round to infinity (the tie rounds
    // to the even neighbor, which is `2^128`).
    let overflow = f64::from(f32::MAX) + 2.0f64.powi(103);
    if x.is_infinite() || x.abs() >= overflow {
        return candidate.is_infinite() && candidate.is_sign_negative() == (x < 0.0);
    }
    if candidate.is_infinite() {
        return false;
    }
    if candidate == 0.0 {
        // A zero result keeps the sign of `x`; it is correct only when no neighbor is nearer.
        if candidate.is_sign_negative() != x.is_sign_negative() {
            return false;
        }
    }

    let center = f64::from(candidate);
    let distance = |other: f64| -> DoubleDouble {
        let diff = DoubleDouble::two_sum(x, -other);
        if diff.hi() < 0.0 || (diff.hi() == 0.0 && diff.lo() < 0.0) {
            diff.neg()
        } else {
            diff
        }
    };

    let own = distance(center);
    for neighbor in [candidate.next_up(), candidate.next_down()] {
        if !neighbor.is_finite() {
            continue;
        }
        let other = distance(f64::from(neighbor));
        let gap = own.sub(other);
        let sign = if gap.hi() != 0.0 { gap.hi() } else { gap.lo() };
        if sign > 0.0 {
            return false;
        }
        if sign == 0.0 && candidate.to_bits() & 1 == 1 {
            // Exact tie: the even mantissa wins.
            return false;
        }
    }

    true
}

fn class_matches(class: NonFinite, value: f64) -> bool {
    non_finite(value) == Some(class)
}

fn decode_wide(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect()
}

fn decode_narrow(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Judge one element against its target: the ULP distance and bound ratio on a pass, the reason
/// and the ULP distance on a miss. `narrow_value` is the F32 element of a narrowed output.
fn judge(
    target: &Target,
    value: f64,
    narrow_value: Option<f32>,
) -> Result<(u32, Option<f64>), (&'static str, u32)> {
    match *target {
        Target::Bits(expected) => {
            let expected = f64::from_bits(expected);
            if expected.is_nan() {
                if value.is_nan() {
                    Ok((0, None))
                } else {
                    Err(("expected a NaN", u32::MAX))
                }
            } else if value.to_bits() == expected.to_bits() {
                Ok((0, None))
            } else {
                Err((
                    "value differs from the correctly rounded F64 result",
                    ulp_f64(value, expected),
                ))
            }
        }
        Target::Narrow(x) => {
            if narrow_ok(x, narrow_value.unwrap_or(f32::NAN)) {
                Ok((0, None))
            } else {
                let near = x as f32;
                Err((
                    "value is not the round-to-nearest-even F32 of the source",
                    ulp_f32(narrow_value.unwrap_or(f32::NAN), near),
                ))
            }
        }
        Target::Class(class) => {
            if class_matches(class, value) {
                Ok((0, None))
            } else {
                Err(("non-finite class differs", u32::MAX))
            }
        }
        Target::Bounded {
            exact,
            abs_sum,
            depth,
            f32_depth,
        } => bounded_ratio(value, (exact, abs_sum, depth), f32_depth)
            .map(|ratio| (0, Some(ratio)))
            .map_err(|reason| (reason, u32::MAX)),
    }
}

/// Score `candidate` (little-endian bytes of `narrow` F32 or F64 elements) against `targets`.
pub(crate) fn score_targets(targets: &[Target], candidate: &[u8], narrow: bool) -> TargetScore {
    let width = if narrow { 4 } else { 8 };
    let mut score = TargetScore {
        status: OracleStatus::Pass,
        bounded: targets
            .iter()
            .any(|target| matches!(target, Target::Bounded { .. })),
        max_ulp: 0,
        max_ratio: None,
        histogram: UlpHistogram::empty(),
        reason: None,
    };

    if candidate.len() != targets.len() * width {
        score.status = OracleStatus::Fail;
        score.reason = Some(format!(
            "output holds {} bytes, expected {} elements of {width} bytes",
            candidate.len(),
            targets.len()
        ));
        return score;
    }

    let wide = if narrow {
        Vec::new()
    } else {
        decode_wide(candidate)
    };
    let thin = if narrow {
        decode_narrow(candidate)
    } else {
        Vec::new()
    };

    for (index, target) in targets.iter().enumerate() {
        let value = if narrow {
            f64::from(thin[index])
        } else {
            wide[index]
        };
        let verdict = judge(target, value, thin.get(index).copied());
        score.record(index, verdict);
    }

    score
}

/// `gamma64_depth * abs_sum + gamma32_f32_depth * abs_sum` (with F64-stage slack when F32 rounds).
fn allowed_error(abs_sum: f64, depth: u64, f32_depth: u64) -> Result<f64, &'static str> {
    let gamma = gamma_f64(depth).ok_or("reduction depth exceeds the F64 bound")?;
    let mut allowed = gamma * abs_sum;

    if f32_depth > 0 {
        let narrow = gamma_f32(f32_depth).ok_or("reduction depth exceeds the F32 bound")?;
        // Slack for the F64 stage that precedes the F32 roundings.
        allowed += narrow * (1.0 + 2.0f64.powi(-20)) * abs_sum;
    }

    Ok(allowed)
}

/// Pairwise statistics of the candidate and the reference against the same targets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PairStats {
    pub max_abs: f64,
    pub max_rel: f64,
    pub sum_sq: f64,
    pub counted: u64,
    pub mismatches: u64,
}

/// Compare a candidate and a reference result that each owe the same contract. Elements with a
/// bound (reductions, contractions) may differ by twice that bound, since each lies within it of
/// the exact value; every other element must satisfy its target on both sides.
pub(crate) fn compare_within_bound(
    targets: &[Target],
    results: (&[u8], &[u8]),
    narrow: bool,
) -> Result<PairStats, String> {
    let (candidate, reference) = results;
    let width = if narrow { 4 } else { 8 };

    if candidate.len() != targets.len() * width || reference.len() != candidate.len() {
        return Err("result lengths differ from the target count".to_string());
    }

    let value = |bytes: &[u8], index: usize| -> f64 {
        let slot = &bytes[index * width..(index + 1) * width];
        if narrow {
            f64::from(f32::from_le_bytes(slot.try_into().expect("f32 slot")))
        } else {
            f64::from_le_bytes(slot.try_into().expect("f64 slot"))
        }
    };

    let mut stats = PairStats::default();
    for (index, target) in targets.iter().enumerate() {
        let (candidate_value, reference_value) = (value(candidate, index), value(reference, index));
        if let Target::Bounded {
            abs_sum,
            depth,
            f32_depth,
            ..
        } = *target
        {
            let allowed = allowed_error(abs_sum, depth, f32_depth)?;
            let diff = (candidate_value - reference_value).abs();
            if !(candidate_value.is_finite() && reference_value.is_finite()) || diff > 2.0 * allowed
            {
                stats.mismatches += 1;
                continue;
            }

            stats.counted += 1;
            stats.max_abs = stats.max_abs.max(diff);
            stats.max_rel = stats.max_rel.max(diff / reference_value.abs().max(1e-300));
            stats.sum_sq += diff * diff;
        } else {
            let one = |bytes: &[u8]| {
                score_targets(
                    std::slice::from_ref(target),
                    &bytes[index * width..(index + 1) * width],
                    narrow,
                )
                .status
            };

            if one(candidate) != OracleStatus::Pass || one(reference) != OracleStatus::Pass {
                stats.mismatches += 1;
            }
        }
    }

    Ok(stats)
}

/// `|value - exact| / allowed`, `allowed = gamma64_depth * abs_sum + gamma32_f32_depth * abs_sum`;
/// `Err` when it exceeds one.
fn bounded_ratio(
    value: f64,
    exact: (DoubleDouble, f64, u64),
    f32_depth: u64,
) -> Result<f64, &'static str> {
    let (exact, abs_sum, depth) = exact;

    if !value.is_finite() || !abs_sum.is_finite() {
        return Err("a finite result was expected");
    }

    let diff = DoubleDouble::from_f64(value).sub(exact);
    let error = (diff.hi() + diff.lo()).abs();
    let allowed = allowed_error(abs_sum, depth, f32_depth)?;

    if allowed == 0.0 {
        return if error == 0.0 {
            Ok(0.0)
        } else {
            Err("exact result is zero with no rounding allowance")
        };
    }

    let ratio = error / allowed;
    if ratio <= 1.0 {
        Ok(ratio)
    } else {
        Err("error exceeds the gamma bound")
    }
}

#[cfg(test)]
mod tests;
