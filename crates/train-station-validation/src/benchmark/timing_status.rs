//! Block status keeps the existing calibration and timing eligibility gates.

use super::timing::timing_shape::{CALIBRATION_MARGIN, Observed, Shaped};

pub(super) fn status_of(
    observed: &Observed,
    shaped: (&Shaped, u64),
    min_block_ns: u64,
) -> (String, Option<String>) {
    let (shaped, block_ns) = shaped;
    if let Some(message) = &observed.failed {
        return ("harness_error".to_string(), Some(message.clone()));
    }
    if observed.skipped || observed.reused || !observed.fenced {
        return (
            "fail".to_string(),
            Some("timing eligibility rejected the block".to_string()),
        );
    }
    if shaped.calibration_failed {
        return (
            "fail".to_string(),
            Some(format!(
                "calibration failure: achieved/attainable {:.3} exceeds 1 + margin {CALIBRATION_MARGIN} at {} ({} band)",
                shaped.fraction, shaped.level, shaped.band_op
            )),
        );
    }
    if block_ns < min_block_ns {
        return (
            "inconclusive".to_string(),
            Some(format!(
                "block {block_ns} ns is shorter than min_block_ns {min_block_ns}"
            )),
        );
    }
    ("pass".to_string(), None)
}
