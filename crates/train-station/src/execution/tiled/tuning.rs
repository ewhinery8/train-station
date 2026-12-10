//! The tuning hook of a tiled invocation: which schedule of the plan's list runs.

use crate::consist::Consist;
use crate::execution::publish::{OutputPlan, input_spec};
use crate::execution::tiled::TiledRun;
use crate::kernel::{KernelConfiguration, SelectionKind};
use crate::runtime::{Candidate, Counter, KeyCache, Resolution, TiledCase, TuningDecline};

/// Builds the tuning subject of a tiled invocation and hands it to `body`. `None`
/// when the region's definition has no canonical identity, so no key can name it.
pub(in crate::execution) fn with_case<R>(
    run: &TiledRun<'_>,
    (output, tracked): (&OutputPlan<'_>, bool),
    body: impl FnOnce(&TiledCase<'_>) -> R,
) -> Option<R> {
    let plan = run.executable.plan();
    let definition = plan.fusion()?.identity()?;
    let worker_limit = run
        .runtime
        .cpu_executor()
        .client_worker_limit(run.runtime.cpu_client())
        .max(1) as u32;

    let inputs: Consist<_> = run.inputs().iter().map(|value| input_spec(value)).collect();

    let case = TiledCase {
        runtime: run.runtime,
        definition: definition.key().as_bytes(),
        inputs: inputs.as_ref(),
        output: output.spec(run.runtime),
        numerics: plan.numerics(),
        configurations: &run.schedule.configurations,
        failure: plan.failure(),
        worker_limit,
        tracked,
        key: KeyCache::new(),
    };

    Some(body(&case))
}

/// The schedule to run and what the record table said about it.
///
/// A measured winner is honoured only when it is one of the plan's finite,
/// prevalidated schedules; its scratch frame exists only for those. Anything else
/// keeps the analytical schedule.
pub(in crate::execution) fn choose(
    run: &TiledRun<'_>,
    (output, tracked): (&OutputPlan<'_>, bool),
) -> (KernelConfiguration, Resolution) {
    let analytical = run.executable.plan().configuration();
    let tuning = run.runtime.tuning();
    let (issued_bytes, flops) = run.work();
    if let Err(kind) = tuning.gate((issued_bytes, flops, analytical.workers())) {
        return (analytical, Resolution::plain(kind));
    }

    let incumbent = Candidate::incumbent(0, analytical);
    let resolved = with_case(run, (output, tracked), |case| {
        tuning.resolve_eligible(case, incumbent)
    });

    let Some(resolution) = resolved else {
        tuning.counters().decline(TuningDecline::Unsupported);
        return (analytical, Resolution::plain(SelectionKind::Analytical));
    };

    let Some(winner) = resolution.winner else {
        return (analytical, resolution);
    };

    let listed = run
        .schedule
        .configurations
        .iter()
        .find(|configuration| configuration.parameters() == winner.configuration.parameters());

    match listed {
        Some(configuration) => (*configuration, resolution),
        None => {
            tuning.counters().bump(Counter::Unlisted);
            (analytical, Resolution::plain(SelectionKind::Analytical))
        }
    }
}
