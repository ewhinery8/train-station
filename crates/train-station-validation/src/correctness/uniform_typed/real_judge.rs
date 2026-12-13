//! Distribution checks are independent of the sampler's SplitMix and Box–Muller code.

use crate::correctness::uniform_typed::real::RealScenario;
use crate::correctness::uniform_typed::real_oracle::{decode, encode};
use crate::worker::WorkerOutcome;

pub(super) fn holds(scenario: RealScenario, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return false;
    };

    let [count, _, _, location, scale, _] = scenario.words.0;
    let width = scenario.kind.dtype().element_stride();

    if outputs.len() != 1
        || outputs[0].shape() != [count]
        || count.checked_mul(width as u64) != Some(outputs[0].bytes().len() as u64)
    {
        return false;
    }

    let location = f64::from(f32::from_bits(location as u32));
    let scale = f64::from(f32::from_bits(scale as u32));

    if scenario.family == "linspace" || !location.is_finite() || !scale.is_finite() || scale < 0.0 {
        return false;
    }

    let mut standardized = Vec::with_capacity(count as usize);
    let half = width == 2;
    let epsilon = if half {
        if scenario.kind == crate::contract::RangeKind::F16 {
            2f64.powi(-10)
        } else {
            2f64.powi(-7)
        }
    } else {
        f64::EPSILON
    };
    let minimum = if half {
        if scenario.kind == crate::contract::RangeKind::F16 {
            2f64.powi(-24)
        } else {
            2f64.powi(-133)
        }
    } else {
        f64::from_bits(1)
    };
    let mut rounding = 0.0f64;

    for lane in outputs[0].bytes().chunks_exact(width) {
        let mut bytes = [0; 8];
        bytes[..width].copy_from_slice(lane);
        let bits = u64::from_le_bytes(bytes);
        let value = decode(scenario.kind, bits);

        if scale == 0.0 {
            // The independent byte oracle owns the candidate's signed-zero contract.
            if value != decode(scenario.kind, encode(scenario.kind, location)) {
                return false;
            }
            continue;
        }

        if !value.is_finite() {
            return false;
        }

        let step = (value.abs().max(location.abs()) * epsilon).max(minimum);
        rounding = rounding.max(step / scale);
        let normalized = (value - location) / scale;

        if scenario.family == "uniform" {
            let lower = decode(scenario.kind, encode(scenario.kind, location));
            let upper = decode(scenario.kind, encode(scenario.kind, location + scale));
            if value < lower || (value >= upper && !(lower == upper && value == lower)) {
                return false;
            }
        } else if normalized.abs() > 8.572 + step / scale {
            return false;
        }

        standardized.push(normalized);
    }

    if standardized.len() < 65_536 || rounding > 0.05 {
        return true;
    }

    let count = standardized.len() as f64;
    let mean = standardized.iter().sum::<f64>() / count;
    let variance = standardized
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;

    let (expected_mean, expected_variance) = if scenario.family == "uniform" {
        (0.5, 1.0 / 12.0)
    } else {
        (0.0, 1.0)
    };

    if (mean - expected_mean).abs() > 0.03 + rounding
        || (variance - expected_variance).abs() > 0.06 + rounding
    {
        return false;
    }

    standardized.sort_by(f64::total_cmp);
    standardized.iter().enumerate().all(|(index, &value)| {
        let cumulative = if scenario.family == "uniform" {
            value
        } else {
            normal_cdf(value)
        };
        let lower = index as f64 / count;
        let upper = (index + 1) as f64 / count;
        (cumulative - lower).abs().max((upper - cumulative).abs()) <= 0.02 + rounding
    })
}

// Five-term normal-tail approximation, checked against numerical quadrature in real_tests.
pub(super) fn normal_cdf(value: f64) -> f64 {
    let magnitude = value.abs();
    let reciprocal = 1.0 / (1.0 + 0.231_641_9 * magnitude);
    let polynomial = reciprocal
        * (0.319_381_530
            + reciprocal
                * (-0.356_563_782
                    + reciprocal
                        * (1.781_477_937
                            + reciprocal * (-1.821_255_978 + reciprocal * 1.330_274_429))));
    let tail = (-0.5 * magnitude * magnitude).exp() * 0.398_942_280_401_432_7 * polynomial;
    if value < 0.0 { tail } else { 1.0 - tail }
}
