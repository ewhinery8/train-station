//! Distribution judge for a `uniform` outcome whose payload is not compared bit for bit: every
//! sample is finite and inside the declared half-open interval, and a population large enough
//! and an interval wide enough to resolve it has the mean and variance of the uniform
//! distribution on that interval (normalized to the unit interval, so the window never assumes
//! `[0, 1)`).
use crate::correctness::linspace_typed::widened;
use crate::correctness::uniform_typed::oracle::LAYOUT_LIMIT;
use crate::worker::WorkerOutcome;

/// Populations from this size are checked against the moment window.
const MOMENT_COUNT: usize = 65_536;

/// Largest normalized deviation of the mean from 0.5 and of the variance from 1/12.
const MOMENT_WINDOW: f64 = 0.01;

/// An interval with fewer than this many F32 steps across it is too coarse for a moment window.
const RESOLVED_STEPS: f64 = 256.0;

pub(super) fn holds(interval: (u32, u32), count: u64, outcome: &WorkerOutcome) -> bool {
    let (WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs)) = outcome else {
        return false;
    };
    let (Some(loc), Some(scale)) = (widened(interval.0), widened(interval.1)) else {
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
        .map(|lane| f64::from(f32::from_le_bytes(*lane)));
    if scale == 0.0 {
        return samples.into_iter().all(|value| value == loc);
    }

    let mut normalized = Vec::new();
    for value in samples {
        if !value.is_finite() || value < loc || value - loc >= scale {
            return false;
        }
        normalized.push((value - loc) / scale);
    }

    let magnitude = loc.abs().max((loc + scale).abs());
    let step = (magnitude * f64::from(f32::EPSILON)).max(f64::from(f32::from_bits(1)));
    if normalized.len() < MOMENT_COUNT || scale < RESOLVED_STEPS * step {
        return true;
    }

    let size = normalized.len() as f64;
    let mean = normalized.iter().sum::<f64>() / size;
    let variance = normalized
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / size;

    (mean - 0.5).abs() < MOMENT_WINDOW && (variance - 1.0 / 12.0).abs() < MOMENT_WINDOW
}
