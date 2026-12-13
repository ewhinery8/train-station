//! Distribution judge for a `normal` outcome whose payload is not compared bit for bit, and which
//! does not call `ln`, `sqrt` or `cos`. Every sample is inside the declared parameters' reach: the
//! standardized value `(sample - loc) / scale` is at most the Box-Muller bound
//! `sqrt(-2 ln 2^-53)` (plus the F32 rounding step), an infinity appears only where the declared
//! parameters can overflow the F32 range, and a population large enough and a `scale` wide enough
//! to resolve it has the mean, variance and tail fractions of the standard normal, standardized by
//! the declared `(loc, scale)` so the window never assumes `(0, 1)`. Zero `scale` yields `loc`.
use crate::correctness::linspace_typed::widened;
use crate::correctness::normal_typed::oracle::LAYOUT_LIMIT;
use crate::worker::WorkerOutcome;

/// Populations from this size are checked against the moment and tail windows.
const MOMENT_COUNT: usize = 65_536;

/// `sqrt(-2 ln 2^-53)`, the largest standard value one Box-Muller draw can reach (8.5714...),
/// written as a literal so the judge never calls the transcendental functions.
const BOUND: f64 = 8.571_4;

/// Smallest F64 magnitude that rounds to an F32 infinity: `2^128 - 2^103`, the midpoint between
/// the largest finite F32 value and `2^128`.
const OVERFLOW: f64 = 3.402_823_567_797_336_6e38;

/// Largest deviation of the mean from 0 (7.7 standard errors at 65,536 samples).
const MEAN_WINDOW: f64 = 0.03;

/// Largest deviation of the variance from 1 (9 standard errors).
const VARIANCE_WINDOW: f64 = 0.05;

/// Largest deviation of the fractions beyond one and two standard deviations (about 0.3173 and
/// 0.0455) from their expected values.
const TAIL_WINDOWS: [(f64, f64, f64); 2] = [(1.0, 0.3173, 0.02), (2.0, 0.0455, 0.01)];

/// A scale with fewer than this many F32 steps per standard deviation is too coarse to resolve.
const RESOLVED_STEPS: f64 = 256.0;

pub(super) fn holds(parameters: (u32, u32), count: u64, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return false;
    };
    let (Some(loc), Some(scale)) = (widened(parameters.0), widened(parameters.1)) else {
        return false;
    };
    if outputs.len() != 1 || count >= LAYOUT_LIMIT || outputs[0].shape() != [count] {
        return false;
    }

    let bytes = outputs[0].bytes();
    if bytes.len() as u64 != count * 4 {
        return false;
    }

    let samples = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|lane| f64::from(f32::from_bits(u32::from_le_bytes(*lane))));
    if scale == 0.0 {
        return samples.into_iter().all(|value| value == loc);
    }

    let reach = scale * BOUND;
    let mut standardized = Vec::new();
    let mut overflowed = false;
    for value in samples {
        if value.is_nan() {
            return false;
        }
        if value.is_infinite() {
            // An infinity is legitimate only where the bound reaches past the F32 range on its side.
            if value.signum() * (loc + value.signum() * reach) < OVERFLOW {
                return false;
            }
            overflowed = true;
            continue;
        }
        let step = (value.abs().max(loc.abs()) * f64::from(f32::EPSILON))
            .max(f64::from(f32::from_bits(1)));
        if (value - loc).abs() > reach + step {
            return false;
        }
        standardized.push((value - loc) / scale);
    }

    let step = ((loc.abs() + reach) * f64::from(f32::EPSILON)).max(f64::from(f32::from_bits(1)));
    if overflowed || standardized.len() < MOMENT_COUNT || scale < RESOLVED_STEPS * step {
        return true;
    }

    let size = standardized.len() as f64;
    let mean = standardized.iter().sum::<f64>() / size;
    let variance = standardized
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / size;
    let tails_hold = TAIL_WINDOWS.iter().all(|&(width, expected, window)| {
        let beyond = standardized
            .iter()
            .filter(|value| value.abs() > width)
            .count() as f64;

        (beyond / size - expected).abs() < window
    });

    mean.abs() < MEAN_WINDOW && (variance - 1.0).abs() < VARIANCE_WINDOW && tails_hold
}
