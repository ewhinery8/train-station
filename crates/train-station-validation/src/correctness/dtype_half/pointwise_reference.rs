//! S17.24 native precision relation. Candidate values retain the exact single-store oracle;
//! ATen's derivative tensors round at each half primitive boundary.

use super::{Scenario, compare_power, decode, encode};
use crate::ViewRecipe;
use crate::correctness::{CheckStatus, ComparisonMetrics, ComparisonOutcome, compare_structure};
use crate::worker::{EncodedTensor, GradSlot};

/// A u10 result is within one F32 ULP. Two neighboring steps around the host-F64
/// result also cover its narrowing and the existing 16-rounding host-F64 error allowance.
/// Pinned vec256_float uses Sleef_{atan2,exp,log1p}f8_u10; scalar tails use libm.
fn float_envelope(value: f64) -> [f32; 5] {
    let center = value as f32;

    if !value.is_finite() || value == 0.0 {
        return [center; 5];
    }

    [
        center.next_down().next_down(),
        center.next_down(),
        center,
        center.next_up(),
        center.next_up().next_up(),
    ]
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct HalfSet {
    words: [u16; 32],
    length: usize,
}

impl HalfSet {
    fn new(value: f64, brain: bool) -> Self {
        let mut set = Self {
            words: [0; 32],
            length: 0,
        };
        set.insert(encode(value, brain));
        set
    }

    fn insert(&mut self, word: u16) {
        if !self.words[..self.length].contains(&word) {
            // Forward logaddexp inserts at most 5 exp choices times 5 log1p
            // choices. Staged gradients have at most 5 exponential choices.
            assert!(self.length < self.words.len());
            self.words[self.length] = word;
            self.length += 1;
        }
    }

    fn accepts(self, word: u16, brain: bool) -> bool {
        self.words[..self.length].iter().any(|&expected| {
            expected == word || decode(expected, brain).is_nan() && decode(word, brain).is_nan()
        })
    }

    fn binary(self, right: Self, (brain, operation): (bool, fn(f64, f64) -> f64)) -> Self {
        let mut result = Self {
            words: [0; 32],
            length: 0,
        };

        for &left in &self.words[..self.length] {
            for &right in &right.words[..right.length] {
                // Half products/adds are represented by F64. F32 has at least
                // 2P+2 bits for P=11 or P=8; preserve its overflow/underflow before H.
                let value = operation(decode(left, brain), decode(right, brain));
                result.insert(encode(f64::from(value as f32), brain));
            }
        }

        result
    }

    fn exponential(self, brain: bool) -> Self {
        let mut result = Self {
            words: [0; 32],
            length: 0,
        };

        for &word in &self.words[..self.length] {
            for value in float_envelope(decode(word, brain).exp()) {
                // The exponential cannot produce a negative subnormal.
                result.insert(encode(
                    f64::from(if value.is_nan() {
                        value
                    } else {
                        value.max(0.0)
                    }),
                    brain,
                ));
            }
        }

        result
    }
}

fn forward(family: &str, (left, right): (f64, f64), brain: bool) -> HalfSet {
    if family == "atan2" {
        let angle = left.atan2(right);
        let mut result = HalfSet::new(angle, brain);
        for value in float_envelope(angle) {
            result.insert(encode(f64::from(value), brain));
        }
        return result;
    }

    if left.is_nan() || right.is_nan() || left == right && left.is_infinite() {
        return HalfSet::new(
            if left.is_nan() || right.is_nan() {
                f64::NAN
            } else {
                left
            },
            brain,
        );
    }

    let maximum = left.max(right) as f32;
    let gap = ((left as f32) - (right as f32)).abs();
    let mut result = HalfSet::new(f64::from(maximum), brain);
    result.length = 0;

    for decay in float_envelope(f64::from(-gap).exp()) {
        for correction in float_envelope(f64::from(decay.max(0.0)).ln_1p()) {
            result.insert(encode(f64::from(maximum + correction.max(0.0)), brain));
        }
    }

    result
}

fn gradient(family: &str, values: [f64; 3], brain: bool) -> [HalfSet; 2] {
    let [left, right, seed] = values;
    let left_set = HalfSet::new(left, brain);
    let right_set = HalfSet::new(right, brain);
    let seed = HalfSet::new(seed, brain);
    let one = HalfSet::new(1.0, brain);

    if family == "atan2" {
        let denominator = left_set.binary(left_set, (brain, |a, b| a * b)).binary(
            right_set.binary(right_set, (brain, |a, b| a * b)),
            (brain, |a, b| a + b),
        );
        let reciprocal = one.binary(
            denominator,
            (brain, |a, b| if b == 0.0 { 0.0 } else { a / b }),
        );
        return [
            seed.binary(right_set, (brain, |a, b| a * b))
                .binary(reciprocal, (brain, |a, b| a * b)),
            seed.binary(HalfSet::new(-left, brain), (brain, |a, b| a * b))
                .binary(reciprocal, (brain, |a, b| a * b)),
        ];
    }

    let partial = |other: HalfSet, input: HalfSet| {
        let difference = other.binary(input, (brain, |a, b| a - b));
        let denominator = one.binary(difference.exponential(brain), (brain, |a, b| a + b));
        seed.binary(denominator, (brain, |a, b| a / b))
    };

    [partial(right_set, left_set), partial(left_set, right_set)]
}

/// This owner models the assigned equal-shape rank-one fixtures and their offset
/// storage leaves. A future broadcast/overlap recipe must supply its own reduction model.
fn inputs(scenario: &Scenario) -> Option<([Vec<f64>; 2], [usize; 2])> {
    let mut values = [Vec::new(), Vec::new()];
    let mut offsets = [0; 2];

    if scenario.fixture.tensors().len() != 2 || scenario.gradients.len() != 2 {
        return None;
    }

    if scenario.fixture.tensors()[0].base_id() == scenario.fixture.tensors()[1].base_id() {
        return None;
    }

    for (index, tensor) in scenario.fixture.tensors().iter().enumerate() {
        let base = scenario
            .fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())?;
        if base.dtype() != if scenario.brain { "bf16" } else { "f16" }
            || tensor.shape().len() != 1
            || tensor.byte_strides() != [2]
            || tensor.byte_offset() % 2 != 0
        {
            return None;
        }

        let count = tensor.shape()[0];
        offsets[index] = tensor.byte_offset() / 2;
        let modeled_view = match tensor.view_recipe() {
            ViewRecipe::Identity => offsets[index] == 0,
            ViewRecipe::Slice { dim: 0, start, end } => {
                *start == offsets[index] && *end == offsets[index] + count
            }
            _ => false,
        };

        if !modeled_view
            || base.shape().len() != 1
            || scenario.gradients[index].bytes().len() != base.bytes().len()
            || scenario.gradients[index].shape() != [base.shape()[0] as u64]
        {
            return None;
        }

        let bytes = base
            .bytes()
            .get(tensor.byte_offset()..tensor.byte_offset() + count * 2)?;
        values[index] = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| decode(u16::from_le_bytes(*word), scenario.brain))
            .collect();
    }

    (values[0].len() == values[1].len() && values[0].len() == scenario.seed.len())
        .then_some((values, offsets))
}

fn outcome(
    reason: Option<String>,
    raw: (&[EncodedTensor], &[EncodedTensor]),
    brain: bool,
) -> ComparisonOutcome {
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut sum_sq = 0.0;
    let mut count = 0;

    for (candidate, reference) in raw.0.iter().zip(raw.1) {
        for (candidate, reference) in candidate
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(reference.bytes().as_chunks::<2>().0)
        {
            let candidate = decode(u16::from_le_bytes(*candidate), brain);
            let reference = decode(u16::from_le_bytes(*reference), brain);
            if candidate.is_finite() && reference.is_finite() {
                let absolute = (candidate - reference).abs();
                max_abs = max_abs.max(absolute);
                max_rel = max_rel.max(absolute / reference.abs().max(f64::MIN_POSITIVE));
                sum_sq += absolute * absolute;
                count += 1;
            }
        }
    }

    let status = if reason.is_none() {
        CheckStatus::Pass
    } else {
        CheckStatus::Fail
    };

    let rms = if count == 0 {
        0.0
    } else {
        (sum_sq / f64::from(count)).sqrt()
    };

    let finite = max_abs.is_finite() && max_rel.is_finite() && rms.is_finite();
    let reason = if finite {
        reason
    } else {
        let notice =
            "native_relation=atan2-logaddexp-source-half-staging-v1 raw_metrics=nonfinite-omitted";
        Some(reason.map_or_else(
            || notice.to_string(),
            |reason| format!("{reason}; {notice}"),
        ))
    };

    ComparisonOutcome {
        status,
        metrics: finite.then_some(ComparisonMetrics {
            max_abs,
            max_rel,
            rms,
            mismatches: u64::from(status == CheckStatus::Fail),
        }),
        reason,
    }
}

pub(in crate::correctness) fn compare_forward(
    family: &str,
    scenario: &Scenario,
    raw: (&[EncodedTensor], &[EncodedTensor]),
) -> ComparisonOutcome {
    let candidate = compare_power(
        raw.0,
        std::slice::from_ref(&scenario.output),
        scenario.brain,
    );
    if candidate.status() != CheckStatus::Pass {
        return candidate;
    }

    let structure = compare_structure(raw.0, raw.1);
    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let Some((values, _)) = inputs(scenario) else {
        return outcome(
            Some("unmodeled native half fixture".into()),
            raw,
            scenario.brain,
        );
    };

    for (index, word) in raw.1[0].bytes().as_chunks::<2>().0.iter().enumerate() {
        if !forward(family, (values[0][index], values[1][index]), scenario.brain)
            .accepts(u16::from_le_bytes(*word), scenario.brain)
        {
            return outcome(
                Some(format!(
                    "native half forward outside source envelope at {index}"
                )),
                raw,
                scenario.brain,
            );
        }
    }

    outcome(None, raw, scenario.brain)
}

pub(in crate::correctness) fn compare_vjp(
    family: &str,
    scenario: &Scenario,
    raw: (&[GradSlot], &[GradSlot]),
) -> ComparisonOutcome {
    let defined = |slots: &[GradSlot]| {
        slots
            .iter()
            .filter_map(|slot| {
                if let GradSlot::Defined(value) = slot {
                    Some(value.clone())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    };

    let candidate = defined(raw.0);
    let reference = defined(raw.1);

    if candidate.len() != raw.0.len() || reference.len() != raw.1.len() {
        return outcome(
            Some("missing native or candidate gradient".into()),
            (&candidate, &reference),
            scenario.brain,
        );
    }

    let accuracy = compare_power(&candidate, &scenario.gradients, scenario.brain);
    if accuracy.status() != CheckStatus::Pass {
        return accuracy;
    }

    let structure = compare_structure(&candidate, &reference);
    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let Some((values, offsets)) = inputs(scenario) else {
        return outcome(
            Some("unmodeled native half VJP fixture".into()),
            (&candidate, &reference),
            scenario.brain,
        );
    };

    for (index, &seed) in scenario.seed.iter().enumerate() {
        let expected = gradient(
            family,
            [values[0][index], values[1][index], f64::from(seed)],
            scenario.brain,
        );

        for slot in 0..2 {
            let position = (index + offsets[slot]) * 2;
            let word = u16::from_le_bytes(
                reference[slot].bytes()[position..position + 2]
                    .try_into()
                    .unwrap(),
            );

            if !expected[slot].accepts(word, scenario.brain) {
                return outcome(
                    Some(format!(
                        "native half VJP outside source envelope at slot {slot}/{index}"
                    )),
                    (&candidate, &reference),
                    scenario.brain,
                );
            }
        }
    }

    for slot in 0..2 {
        let words = reference[slot].bytes().as_chunks::<2>().0;
        if words[..offsets[slot]]
            .iter()
            .chain(&words[offsets[slot] + scenario.seed.len()..])
            .any(|word| *word != [0, 0])
        {
            return outcome(
                Some("native half VJP wrote outside the view".into()),
                (&candidate, &reference),
                scenario.brain,
            );
        }
    }

    outcome(None, (&candidate, &reference), scenario.brain)
}

#[cfg(test)]
mod tests;
