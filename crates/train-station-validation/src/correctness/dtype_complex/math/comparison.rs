//! The comparison rule and verdict of the complex math rows.
use crate::correctness::CheckStatus;
use crate::correctness::dtype_complex::Scenario;
use crate::correctness::dtype_complex::math::{ULPS, real_output};
use crate::worker::EncodedTensor;

/// How one comparison treats a component pair.
#[derive(Clone, Copy)]
pub(in crate::correctness) struct Rule {
    /// Components per element: one for a real output, two for a complex one.
    lanes: usize,
    ulps: f64,
    floor: f64,
    /// Whether a zero's sign must match: the oracle fixes it, but LibTorch's whole-tensor `neg`
    /// returns `+0` where the scalar path and the library give `-0`.
    zero_sign: bool,
}

/// The rule for the forward value (`order` 0) or the gradient of a scenario, against the oracle
/// or (`reference`) LibTorch's output.
pub(in crate::correctness) fn rule(
    family: &str,
    order: u32,
    scenario: &Scenario,
    reference: bool,
) -> Rule {
    let eps = if scenario.narrow {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };

    let seed_peak = scenario
        .seed
        .bytes()
        .chunks(if scenario.narrow { 4 } else { 8 })
        .map(|chunk| {
            if scenario.narrow {
                f64::from(f32::from_le_bytes(chunk.try_into().expect("f32 word")))
            } else {
                f64::from_le_bytes(chunk.try_into().expect("f64 word"))
            }
            .abs()
        })
        .fold(0.0, f64::max);

    Rule {
        zero_sign: !(reference && family == "neg"),
        lanes: if real_output(family) && order == 0 {
            1
        } else {
            2
        },
        ulps: if family == "neg" { 0.0 } else { ULPS },
        floor: if matches!(family, "expm1" | "tan" | "tanh" | "sigmoid") && order != 0 {
            // `tan` and `tanh` round `y` and `y^2` before `1 + y^2` and `1 - y^2`, and `sigmoid`
            // forms `1 - y` from the rounded output (it cancels where `y` saturates): about two
            // roundings of a unit.
            (if family == "expm1" { 1.0 } else { 2.0 }) * ULPS * eps * seed_peak
        } else {
            0.0
        },
    }
}

fn components(bytes: &[u8], narrow: bool) -> Vec<f64> {
    if narrow {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect()
    } else {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| f64::from_le_bytes(*word))
            .collect()
    }
}

/// Compare one tensor: shapes and nonfinite classes exactly, finite components within `rule`.
pub(in crate::correctness) fn judge(
    rule: Rule,
    actual: &EncodedTensor,
    expected: &EncodedTensor,
    narrow: bool,
) -> (CheckStatus, Option<String>) {
    let fail = |reason: String| (CheckStatus::Fail, Some(reason));
    if actual.shape() != expected.shape() || actual.bytes().len() != expected.bytes().len() {
        return fail("complex math shape".into());
    }
    if rule.ulps == 0.0 {
        let (got, want) = (
            components(actual.bytes(), narrow),
            components(expected.bytes(), narrow),
        );
        return match got.iter().zip(&want).position(|(c, r)| {
            if rule.zero_sign {
                c.to_bits() != r.to_bits()
            } else {
                c != r
            }
        }) {
            None => (CheckStatus::Pass, None),
            Some(index) => fail(format!(
                "complex math component {index}: {:?} against {:?}",
                got[index], want[index]
            )),
        };
    }

    let eps = if narrow {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    let (got, want) = (
        components(actual.bytes(), narrow),
        components(expected.bytes(), narrow),
    );

    for (element, (got, want)) in got
        .chunks(rule.lanes)
        .zip(want.chunks(rule.lanes))
        .enumerate()
    {
        let scale = want
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0f64, |peak, v| peak.max(v.abs()));
        let tolerance = rule.ulps * eps * scale + rule.floor;
        for (&c, &r) in got.iter().zip(want) {
            let matches = if r.is_nan() {
                c.is_nan()
            } else if r.is_infinite() {
                c == r
            } else {
                c.is_finite() && (c - r).abs() <= tolerance
            };
            if !matches {
                return fail(format!(
                    "complex math element {element}: {c:e} against {r:e} (tolerance {tolerance:e})"
                ));
            }
        }
    }

    (CheckStatus::Pass, None)
}
