//! Timed LibTorch scopes. Leaves and seeds are built before the clock.

use crate::worker::timed::clock::Clock;

use super::ffi::{NativeCase, RunDescriptor};
use super::wire::{TimingPattern, TimingScope};
use super::{CaseRequest, WorkerOutcome};

pub fn run_timed(request: &CaseRequest) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::process("timed reference missing ticket"))?;

    if request.run_kind() == crate::worker::RunKind::DispatchProof
        && ticket.scope() == TimingScope::ProcessCold
    {
        return Err(ValidationError::setup(
            "process_cold proof requires a controller-owned fresh process and exit receipt",
        ));
    }
    if request.run_kind() == crate::worker::RunKind::DispatchProof && request.seed().is_some() {
        return Err(ValidationError::setup(
            "lifecycle proof requires the owning recipe's shared cotangent",
        ));
    }
    if request.run_kind() == crate::worker::RunKind::DispatchProof && ticket.owners() > 1 {
        return proof::owners(request);
    }
    if request.run_kind() == crate::worker::RunKind::DispatchProof
        && ticket.mutant() != crate::worker::TimingMutant::None
    {
        return Err(ValidationError::process(
            "native lifecycle proof rejects planted work faults",
        ));
    }
    if let Some(prepared) = super::timed::prepared_literal(request)? {
        return run_timed(&prepared);
    }
    if super::timed::stages::StageSet::is_envelope(request.fixture()) {
        return stages::run(request);
    }
    if crate::contract::is_typed_arange(request.operation_name(), request.semantic_version()) {
        return Err(ValidationError::process(
            "typed arange has no timed reference",
        ));
    }
    if crate::contract::construction::is_construction(request.operation_name())
        && ticket.pattern() != TimingPattern::Repeated
    {
        return Err(ValidationError::process(
            "construction timing supports repeated calls only",
        ));
    }

    match ticket.scope() {
        TimingScope::ForwardWarm => run_scope(request, false, Scope::Forward),
        TimingScope::ForwardBackward => run_scope(request, true, Scope::ForwardBackward),
        TimingScope::BackwardOnly => run_scope(request, true, Scope::BackwardOnly),
        TimingScope::RetainedBackward => run_scope(request, true, Scope::Retained),
        TimingScope::ForwardCold if request.run_kind() == crate::worker::RunKind::DispatchProof => {
            run_scope(request, false, Scope::Forward)
        }
        _ => Err(ValidationError::process(
            "timed reference supports forward_warm and backward scopes only",
        )),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Scope {
    Forward,
    ForwardBackward,
    BackwardOnly,
    Retained,
}

fn measure_alternating(
    cases: (&NativeCase, &NativeCase),
    counts: (u16, u32),
    clock: Clock,
) -> Result<(u64, u64), ValidationError> {
    establish_domain(cases.0)?;
    establish_domain(cases.1)?;
    let (warmup, iterations) = counts;

    let select = |index: u32| {
        if index.is_multiple_of(2) {
            cases.0
        } else {
            cases.1
        }
    };

    for index in 0..u32::from(warmup) {
        drop(select(index).run(&RunDescriptor::forward_timed())?);
    }

    let started = clock.start();
    let mut last = None;
    for index in 0..iterations.max(1) {
        last = Some(select(u32::from(warmup) + index).run(&RunDescriptor::forward_timed())?);
    }

    let kernel_ns = Clock::elapsed(started);
    Ok((kernel_ns, output_bytes(&last.expect("one iteration"))?))
}

/// One untimed forward, outside the clock, so domain failures still surface.
fn establish_domain(case: &NativeCase) -> Result<(), ValidationError> {
    drop(case.run(&RunDescriptor::forward())?);
    Ok(())
}

fn measure<const SNAPSHOT: bool>(
    case: &NativeCase,
    timed: RunDescriptor,
    (counts, clock): ((u16, u32), Clock),
) -> Result<(u64, u64), ValidationError> {
    let (kernel_ns, last) =
        measure_repeated_with_clock::<SNAPSHOT, _>(|| case.run(&timed), counts, clock)?;
    Ok((kernel_ns, output_bytes(&last)?))
}

/// Publishes and drops every observed output/leaf gradient inside
/// the completed-work clock, including the final iteration. Imports stay outside.
fn measure_completed(
    case: &NativeCase,
    (descriptor, ordinals): (RunDescriptor, u32),
    (counts, clock): ((u16, u32), Clock),
) -> Result<(u64, u64), ValidationError> {
    let probe = case.run(&descriptor)?;
    let mut bytes = 0u64;
    for ordinal in 0..ordinals {
        bytes = bytes.saturating_add(output_bytes_at(&probe, ordinal)?);
    }

    drop(probe);
    let elapsed = completed::measure_with_clock(|| case.run(&descriptor), counts, clock)?;

    Ok((elapsed, bytes))
}

#[cfg(test)]
fn measure_repeated<const SNAPSHOT: bool, T>(
    invoke: impl FnMut() -> Result<T, ValidationError>,
    counts: (u16, u32),
) -> Result<(u64, T), ValidationError> {
    measure_repeated_with_clock::<SNAPSHOT, T>(invoke, counts, Clock::Collect)
}

fn measure_repeated_with_clock<const SNAPSHOT: bool, T>(
    mut invoke: impl FnMut() -> Result<T, ValidationError>,
    counts: (u16, u32),
    clock: Clock,
) -> Result<(u64, T), ValidationError> {
    let (warmup, iterations) = counts;
    let mut previous = None;
    for _ in 0..warmup {
        if SNAPSHOT {
            previous = Some(invoke()?);
        } else {
            drop(invoke()?);
        }
    }

    let iterations = iterations.max(1);
    let started = clock.start();

    for _ in 1..iterations {
        if SNAPSHOT {
            // The previous destination lives through completion of its replacement,
            // matching snapshot copy_ rather than freeing it before allocation.
            previous = Some(invoke()?);
        } else {
            drop(invoke()?);
        }
    }

    let last = invoke()?;
    drop(previous);
    let kernel_ns = Clock::elapsed(started);

    Ok((kernel_ns, last))
}

fn backward_only(
    case: &NativeCase,
    counts: (u16, u32),
    ((preparation, ordinals), clock): ((RunDescriptor, u32), Clock),
) -> Result<(u64, u64), ValidationError> {
    let (warmup, iterations) = counts;

    for _ in 0..warmup {
        drop(case.run(&preparation)?);
        drop(case.run(&RunDescriptor::backward_timed())?);
    }

    let iterations = iterations.max(1);
    let mut total = 0u64;
    let mut bytes = 0u64;

    for index in 0..iterations {
        drop(case.run(&preparation)?);
        let started = clock.start();
        let last = case.run(&RunDescriptor::backward_timed())?;
        total = total.saturating_add(Clock::elapsed(started));

        if index + 1 == iterations {
            for ordinal in 0..ordinals {
                bytes = bytes.saturating_add(output_bytes_at(&last, ordinal)?);
            }
        }
    }

    Ok((total, bytes))
}

use crate::ValidationError;

#[cfg(test)]
mod tests;

mod scope;
mod stages;
use scope::run_scope;

mod seed;

mod training;

mod completed;
mod proof;
use completed::{output_bytes, output_bytes_at};
