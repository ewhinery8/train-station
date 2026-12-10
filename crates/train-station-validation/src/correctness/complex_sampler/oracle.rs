//! Independent stream-word arithmetic and component-distribution checks.

use crate::ValidationError;
use crate::correctness::arange_typed::Expected;
use crate::correctness::complex_sampler::Scenario;
use crate::worker::WorkerOutcome;

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn word(seed: u64, coordinate: u64, stream: u64) -> u64 {
    mix(mix(seed)
        .wrapping_add(coordinate.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(stream.wrapping_mul(0xd134_2543_de82_ef95)))
}

pub(super) fn expected(scenario: Scenario) -> Result<Expected, ValidationError> {
    let [count, seed, counter, location, scale, _] = scenario.words.0;

    if count > 1 << 20 || counter.checked_add(count).is_none() {
        return Err(ValidationError::setup("complex sampler oracle count"));
    }

    let location = f64::from(f32::from_bits(location as u32));
    let scale = f64::from(f32::from_bits(scale as u32));
    let narrow = scenario.dtype == "c64";
    let mut bytes = Vec::new();

    for index in 0..count {
        for component in 0..2 {
            let value = if scale == 0.0 {
                location
            } else if scenario.family == "uniform" {
                let shift = if narrow { 40 } else { 11 };
                let unit = (word(seed, counter + index, component) >> shift) as f64
                    / (1u64 << (64 - shift)) as f64;
                let raw = location + scale * unit;
                let upper = location + scale;
                if narrow {
                    let rounded = raw as f32;
                    if rounded >= upper as f32 {
                        f64::from((upper as f32).next_down().max(location as f32))
                    } else {
                        f64::from(rounded)
                    }
                } else if raw >= upper {
                    upper.next_down().max(location)
                } else {
                    raw
                }
            } else {
                let first = ((word(seed, counter + index, component * 2) >> 11) + 1) as f64
                    / 9_007_199_254_740_992.0;
                let angle = (word(seed, counter + index, component * 2 + 1) >> 11) as f64
                    * (std::f64::consts::TAU / 9_007_199_254_740_992.0);
                let standard = (-2.0 * first.ln()).sqrt() * angle.cos();
                location + (scale / std::f64::consts::SQRT_2) * standard
            };

            if narrow {
                bytes.extend((value as f32).to_bits().to_le_bytes());
            } else {
                bytes.extend(value.to_bits().to_le_bytes());
            }
        }
    }

    Ok(Expected::Values {
        count: count as usize,
        bytes,
    })
}

pub(super) fn law(scenario: Scenario, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. }) = outcome else {
        return false;
    };
    let [count, _, _, location, scale, _] = scenario.words.0;
    let width = if scenario.dtype == "c64" { 4 } else { 8 };

    if outputs.len() != 1
        || outputs[0].shape() != [count]
        || outputs[0].bytes().len() as u64 != count * width * 2
    {
        return false;
    }

    let location = f64::from(f32::from_bits(location as u32));
    let scale = f64::from(f32::from_bits(scale as u32));
    let values: Vec<f64> = outputs[0]
        .bytes()
        .chunks_exact(width as usize)
        .map(|bytes| {
            if width == 4 {
                f64::from(f32::from_le_bytes(bytes.try_into().unwrap()))
            } else {
                f64::from_le_bytes(bytes.try_into().unwrap())
            }
        })
        .collect();

    if scale == 0.0 {
        return values.iter().all(|value| *value == location);
    }

    let deviation = if scenario.family == "uniform" {
        scale
    } else {
        scale / std::f64::consts::SQRT_2
    };

    let epsilon = if width == 4 {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };

    let minimum = if width == 4 {
        f64::from(f32::from_bits(1))
    } else {
        f64::from_bits(1)
    };

    let rounding = values
        .iter()
        .map(|value| (value.abs().max(location.abs()) * epsilon).max(minimum) / deviation)
        .fold(0.0, f64::max);

    let normalized: Vec<_> = values
        .iter()
        .map(|value| (*value - location) / deviation)
        .collect();

    if normalized.iter().any(|value| !value.is_finite()) {
        return false;
    }

    if scenario.family == "uniform" {
        let upper = if width == 4 {
            f64::from((location + scale) as f32)
        } else {
            location + scale
        };
        if values.iter().any(|value| {
            *value < location || (*value >= upper && !(upper == location && *value == location))
        }) {
            return false;
        }
    } else if normalized
        .iter()
        .any(|value| value.abs() > 8.572 + rounding)
    {
        return false;
    }

    if count < 65_536 || rounding > 0.05 {
        return true;
    }

    let (expected_mean, expected_variance) = if scenario.family == "uniform" {
        (0.5, 1.0 / 12.0)
    } else {
        (0.0, 1.0)
    };

    let mut centered = Vec::new();
    for component in 0..2 {
        let mut samples: Vec<_> = normalized
            .iter()
            .skip(component)
            .step_by(2)
            .copied()
            .collect();

        let mean = samples.iter().sum::<f64>() / count as f64;
        let variance = samples
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / count as f64;

        if (mean - expected_mean).abs() > 0.03 + rounding
            || (variance - expected_variance).abs() > 0.06 + rounding
        {
            return false;
        }

        centered.push(mean);
        samples.sort_by(f64::total_cmp);

        if !samples.iter().enumerate().all(|(index, &value)| {
            let cdf = if scenario.family == "uniform" {
                value
            } else {
                normal_cdf(value)
            };
            (cdf - index as f64 / count as f64)
                .abs()
                .max((cdf - (index + 1) as f64 / count as f64).abs())
                <= 0.02 + rounding
        }) {
            return false;
        }
    }

    let covariance = normalized
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0] - centered[0]) * (pair[1] - centered[1]))
        .sum::<f64>()
        / count as f64;

    covariance.abs() <= 0.06 + rounding
}

fn normal_cdf(value: f64) -> f64 {
    let reciprocal = 1.0 / (1.0 + 0.231_641_9 * value.abs());
    let polynomial = reciprocal
        * (0.319_381_530
            + reciprocal
                * (-0.356_563_782
                    + reciprocal
                        * (1.781_477_937
                            + reciprocal * (-1.821_255_978 + reciprocal * 1.330_274_429))));
    let tail = (-0.5 * value * value).exp() * 0.398_942_280_401_432_7 * polynomial;

    if value < 0.0 { tail } else { 1.0 - tail }
}
