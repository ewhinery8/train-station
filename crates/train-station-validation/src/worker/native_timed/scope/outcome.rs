//! Native timing receipt construction from the resolved operation and completed byte counts.

use super::{Scope, ScopePlan, StagedScope};
use crate::worker::native::matmul_flops;
use crate::worker::{TimedFacts, WorkerOutcome, timed_paths};

pub(super) fn timed_outcome(
    plan: &ScopePlan,
    staged: &StagedScope,
    (kernel_ns, output_bytes, training): (u64, u64, bool),
) -> WorkerOutcome {
    let ticket = plan.ticket;
    let owned = &staged.owned;
    let input_bytes = owned
        .descriptors
        .iter()
        .map(|item| item.storage_bytes)
        .sum::<u64>();
    let traffic = input_bytes + output_bytes;
    let iterations = ticket.iterations().max(1);

    let flops = if training {
        // Public native internals are not counted by the candidate Matmul grammar.
        0
    } else if matches!(plan.request.operation_name(), "conv1d" | "conv2d") {
        let channels = u64::from(plan.pair.right.1[0]).max(1);
        let terms = owned.descriptors[1].storage_bytes / 4 / channels;
        let passes = match plan.scope {
            Scope::Forward => 1,
            Scope::ForwardBackward => 1 + plan.tracking.count_ones() as u64,
            _ => plan.tracking.count_ones() as u64,
        };
        (output_bytes / 4)
            .saturating_mul(terms)
            .saturating_mul(2)
            .saturating_mul(passes)
    } else {
        matmul_flops(&plan.pair)
    };
    let issued = if training { 0 } else { traffic };
    let facts = TimedFacts::new(kernel_ns, (flops, traffic, issued, issued))
        .with_output(output_bytes, iterations)
        .with_grant(staged.threads, 0)
        .with_flags(timed_paths::FLAG_FENCE);

    WorkerOutcome::Timed {
        facts,
        owner_walls: Vec::new(),
        paths: Vec::new(),
    }
}
