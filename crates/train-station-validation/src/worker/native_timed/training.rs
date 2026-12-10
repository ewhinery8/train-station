//! Public completion/publication/reset/result-drop clocks for step90 recipes only.
use super::Clock;

use super::{NativeCase, Scope, ValidationError};
use crate::worker::ffi::RunDescriptor;

pub(super) fn measure_training(
    case: &NativeCase,
    (scope, tracked, projected): (Scope, u32, bool),
    (counts, clock): ((u16, u32), Clock),
) -> Result<(u64, u64), ValidationError> {
    let (warmup, iterations) = counts;

    match scope {
        Scope::Forward => drop(case.run(&RunDescriptor::forward())?),
        Scope::ForwardBackward => drop(case.run(&RunDescriptor::prepare_tracked())?),
        Scope::Retained => drop(case.run(&RunDescriptor::retained_prepare())?),
        Scope::BackwardOnly => {}
    }

    let descriptor = match scope {
        Scope::Forward => RunDescriptor::forward_timed(),
        Scope::ForwardBackward => RunDescriptor::forward_backward_timed(),
        Scope::BackwardOnly => RunDescriptor::backward_timed(),
        Scope::Retained => RunDescriptor::retained_timed(),
    };

    for _ in 0..warmup {
        if matches!(scope, Scope::BackwardOnly) {
            drop(case.run(&RunDescriptor::backward_prepare())?);
        }
        drop(case.run(&descriptor)?);
    }

    let nanoseconds = if matches!(scope, Scope::BackwardOnly) {
        let mut elapsed = 0u64;
        for _ in 0..iterations.max(1) {
            drop(case.run(&RunDescriptor::backward_prepare())?);
            let start = clock.start();
            drop(case.run(&descriptor)?);
            elapsed = elapsed.saturating_add(Clock::elapsed(start));
        }
        elapsed
    } else {
        let start = clock.start();
        for _ in 0..iterations.max(1) {
            drop(case.run(&descriptor)?);
        }
        Clock::elapsed(start)
    };

    // Metadata export/copy is outside the clock, just as candidate trace capture.
    if matches!(scope, Scope::BackwardOnly) {
        drop(case.run(&RunDescriptor::backward_prepare())?);
    }

    let capture = case.run(&descriptor)?;
    let mut bytes = 0u64;
    let output_count = match scope {
        Scope::Forward => 1 + u32::from(projected),
        Scope::ForwardBackward => 1 + u32::from(projected) + tracked,
        _ => tracked,
    };

    for ordinal in 0..output_count {
        bytes = bytes.saturating_add(super::output_bytes_at(&capture, ordinal)?);
    }

    Ok((nanoseconds, bytes))
}
