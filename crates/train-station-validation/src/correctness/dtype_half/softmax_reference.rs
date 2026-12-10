//! Pinned CPU log-softmax backward staging, separate from the canonical candidate oracle.
//! DEFAULT performs a rounded F32 multiply/subtract; AVX2/FMA and AVX512 contract it. Both
//! native targets retain the published half output and round the resulting gradient once.

use crate::correctness::dtype_half::{Scenario, compare_power, decode, encode};
use crate::correctness::{CheckStatus, ComparisonOutcome};
use crate::worker::{EncodedTensor, GradSlot};

/// The native CPU configurations produce different stored F16 words for this seeded row.
pub(super) fn is_divergence(scenario: &Scenario, order: u32) -> bool {
    order == 1 && scenario.name == "half_f16_log_softmax_transposed_axis0"
}

fn native_fuses() -> bool {
    if std::env::var("ATEN_CPU_CAPABILITY").is_ok_and(|value| value == "default") {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn failure(reason: &str) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        metrics: None,
        reason: Some(reason.into()),
    }
}

/// Native source target for these equal-logit fixtures and their exact-F32-sum seeds.
/// The seed-sum exactness proof stays in typed_softmax::expected; this target changes only
/// exp precision and the fused/unfused native epilogue, never candidate accuracy or bounds.
fn expected(scenario: &Scenario) -> Option<Vec<EncodedTensor>> {
    let [tensor] = scenario.fixture.tensors() else {
        return None;
    };
    let [base] = scenario.fixture.bases() else {
        return None;
    };

    if !scenario.name.contains("_log_softmax_") || scenario.attributes.len() != 8 {
        return None;
    }

    let shape = tensor.shape();
    let count: usize = shape.iter().product();
    let axis = i64::from_le_bytes(scenario.attributes.as_slice().try_into().ok()?);
    let axis = if shape.is_empty() {
        0
    } else {
        axis.rem_euclid(shape.len() as i64) as usize
    };
    let extent = shape.get(axis).copied().unwrap_or(1);
    let inner: usize = shape.get(axis + 1..).unwrap_or(&[]).iter().product();
    let output_words = scenario.output.bytes().as_chunks::<2>().0;

    if output_words.len() != count || scenario.seed.len() != count {
        return None;
    }

    let rows = if count == 0 { 0 } else { count / extent };
    let mut totals = vec![0.0f32; rows];

    for logical in 0..count {
        let outer = logical / (extent * inner);
        totals[outer * inner + logical % inner] += scenario.seed[logical];
    }

    let fused = native_fuses();
    let mut contributions = vec![Vec::new(); base.bytes().len() / 2];

    for (logical, &word) in output_words.iter().enumerate() {
        let outer = logical / (extent * inner);
        let column = logical % inner;
        let total = totals[outer * inner + column];
        let saved = decode(u16::from_le_bytes(word), scenario.brain) as f32;
        let probability = saved.exp();

        let gradient = if fused {
            (-probability).mul_add(total, scenario.seed[logical])
        } else {
            scenario.seed[logical] - probability * total
        };

        let mut remainder = logical;
        let mut byte = tensor.byte_offset() as isize;
        for (&dimension, &stride) in shape.iter().zip(tensor.byte_strides()).rev() {
            byte += (remainder % dimension) as isize * stride;
            remainder /= dimension;
        }

        let stored = decode(encode(f64::from(gradient), scenario.brain), scenario.brain) as f32;
        contributions[byte as usize / 2].push(stored);
    }

    let bytes = contributions
        .into_iter()
        .flat_map(|parts| {
            let gradient = if let [value] = parts.as_slice() {
                *value
            } else {
                parts.iter().copied().fold(0.0f32, |sum, value| sum + value)
            };
            encode(f64::from(gradient), scenario.brain).to_le_bytes()
        })
        .collect();

    Some(vec![EncodedTensor::new(
        base.shape().iter().map(|&extent| extent as u64).collect(),
        bytes,
    )])
}

pub(in crate::correctness) fn compare_native(
    scenario: &Scenario,
    native: &[EncodedTensor],
) -> ComparisonOutcome {
    let Some(expected) = expected(scenario) else {
        return failure("unmodeled native half log-softmax fixture");
    };
    let mut compared = compare_power(native, &expected, scenario.brain);

    if compared.status() == CheckStatus::Pass {
        compared.reason = Some(format!(
            "native_divergence=half-log-softmax-native-fma-epilogue native_relation=half-log-softmax-cpu-staging-v1 native_target={} canonical_target=separate-f32-multiply-subtract",
            if native_fuses() {
                "f32-exp-fma"
            } else {
                "f32-exp-unfused"
            }
        ));
    }

    compared
}

pub(in crate::correctness) fn compare_vjp(
    scenario: &Scenario,
    candidate: &[GradSlot],
    native: &[GradSlot],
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

    let actual = defined(candidate);
    let reference = defined(native);

    if actual.len() != candidate.len() || reference.len() != native.len() {
        return failure("native or candidate half log-softmax gradient is missing");
    }

    let accuracy = compare_power(&actual, &scenario.gradients, scenario.brain);

    if accuracy.status() != CheckStatus::Pass {
        return accuracy;
    }
    let mut compared = compare_native(scenario, &reference);

    if compared.status() == CheckStatus::Pass {
        let differences = actual
            .iter()
            .zip(&reference)
            .map(|(left, right)| {
                left.bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(right.bytes().as_chunks::<2>().0)
                    .filter(|(left, right)| left != right)
                    .count()
            })
            .sum::<usize>();
        compared.reason = Some(format!(
            "native_divergence=half-log-softmax-native-fma-epilogue native_relation=half-log-softmax-cpu-staging-v1 native_target={} candidate_oracle=exact-canonical-separate-f32-multiply-subtract raw_half_word_differences={differences}",
            if native_fuses() {
                "f32-exp-fma"
            } else {
                "f32-exp-unfused"
            }
        ));
    }

    compared
}

#[cfg(test)]
mod tests;
