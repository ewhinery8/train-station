//! The shortlist a session measures: the incumbent, the serial schedule, then the
//! analytically best proposals, within the policy bound.

use std::any::Any;

use crate::kernel::{
    ConfigurationParameters, ConfigurationQuery, CostInput, KernelConfiguration, KernelSignature,
    MAX_CANDIDATES, MAX_PROPOSALS, eligible_kernels, estimate_cost,
};
use crate::operation::{CatalogOpId, OperationDescriptor};
use crate::runtime::tuning::record::Candidate;
use crate::runtime::tuning::subject::{Barren, Order, Proposed, Subject};
use crate::runtime::{HardwareSnapshot, Runtime};

/// Proposal pages a kernel may be asked for: eight of eight schedules.
const PAGES: u8 = (MAX_PROPOSALS / MAX_CANDIDATES) as u8;

/// The facts of one call that enumeration needs.
pub(crate) struct Call<'a> {
    pub(crate) runtime: &'a Runtime,
    pub(crate) descriptor: &'a OperationDescriptor,
    pub(crate) operation: CatalogOpId,
    pub(crate) attributes: &'a (dyn Any + Send + Sync),
    pub(crate) signature: KernelSignature<'a>,
    pub(crate) hardware: &'a HardwareSnapshot,
    pub(crate) worker_limit: u32,
    /// The call was recorded for gradients and is never replayed.
    pub(crate) tracked: bool,
}

/// A bounded candidate list and how many schedules replay eligibility or bounds excluded.
pub(crate) struct Shortlist {
    pub(crate) candidates: Vec<Candidate>,
    pub(crate) omitted: usize,
}

/// A schedule a neighbouring shape bucket measured as a winner. It is only a
/// proposal: it enters a shortlist and must win its own trials.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Hint {
    pub(crate) kernel_index: u32,
    pub(crate) parameters: ConfigurationParameters,
}

pub(crate) fn ranking(configuration: &KernelConfiguration) -> u64 {
    let bandwidth = configuration.traversal().elementwise_bandwidth();
    estimate_cost(CostInput::from_work(
        configuration.workers(),
        configuration.work(),
        bandwidth,
    ))
    .ranking()
}

/// Every replayable proposal of every eligible kernel for a single-operation call,
/// in kernel then page order, with the already-admitted incumbent among them.
pub(crate) fn operation_proposals(call: &Call<'_>, incumbent: Candidate) -> Proposed {
    let catalog = call.runtime.catalog();
    let team_bytes_kib = call.runtime.tuning().team_bytes_kib();
    let mut all: Vec<Candidate> = Vec::new();
    let mut omitted = 0usize;

    for kernel_index in eligible_kernels(catalog, (call.operation, call.attributes), call.signature)
    {
        let kernel = &catalog.kernels()[kernel_index as usize];
        for page in 0..PAGES {
            let query =
                ConfigurationQuery::new(call.signature, Some(call.hardware), call.worker_limit)
                    .proposing(page)
                    .with_team_bytes_kib(team_bytes_kib);
            let set = kernel.configurations(call.attributes, query);
            for configuration in set.as_slice() {
                if configuration.force_only() {
                    continue;
                }
                if !configuration.replay() {
                    omitted += 1;
                    continue;
                }
                let parameters = configuration.parameters();
                if all.iter().any(|existing| {
                    existing.kernel_index == kernel_index
                        && existing.configuration.parameters() == parameters
                }) {
                    continue;
                }
                if all.len() == MAX_PROPOSALS {
                    omitted += 1;
                } else {
                    all.push(Candidate {
                        kernel_index,
                        ordinal: all.len() as u8,
                        configuration: *configuration,
                    });
                }
            }

            if set.omitted() == 0 {
                break;
            }
            if page + 1 == PAGES {
                omitted += set.omitted();
            }
        }
    }

    let parameters = incumbent.configuration.parameters();
    let position = all.iter().position(|candidate| {
        candidate.kernel_index == incumbent.kernel_index
            && candidate.configuration.parameters() == parameters
    });
    let incumbent_index = position.unwrap_or_else(|| {
        all.insert(0, incumbent);
        0
    });

    Proposed {
        candidates: all,
        incumbent: incumbent_index,
        omitted,
        order: Order::Analytical,
    }
}

/// Orders `proposed` incumbent first and applies the bound `limit`. `hints` are
/// schedules a neighbouring shape bucket won with: they move ahead of the analytical
/// rest so a bound cannot cut them, and they still have to win their own trials.
pub(crate) fn shortlist(
    proposed: Proposed,
    (limit, hints): (usize, &[Hint]),
) -> Result<Shortlist, Barren> {
    let Proposed {
        mut candidates,
        incumbent,
        omitted,
        order,
    } = proposed;
    let mut omitted = omitted;
    let first = candidates.remove(incumbent);
    let mut ranked = vec![first];

    if order == Order::Analytical {
        candidates.sort_by_key(|candidate| ranking(&candidate.configuration));
        let serial = candidates.iter().position(|candidate| {
            candidate.kernel_index == first.kernel_index && candidate.configuration.workers() == 1
        });
        if let Some(serial) = serial {
            ranked.push(candidates.remove(serial));
        }
    } else if !candidates.is_empty() {
        ranked.push(candidates.remove(0));
    }

    for hint in hints {
        let found = candidates.iter().position(|candidate| {
            candidate.kernel_index == hint.kernel_index
                && candidate.configuration.parameters() == hint.parameters
        });
        if let Some(found) = found {
            ranked.push(candidates.remove(found));
        }
    }

    ranked.append(&mut candidates);
    omitted += ranked.len().saturating_sub(limit);
    ranked.truncate(limit);

    if ranked.len() < 2 {
        return Err(Barren::NoCandidates { omitted });
    }

    Ok(Shortlist {
        candidates: ranked,
        omitted,
    })
}

/// `proposed` without the schedules above the trial worker ceiling `workers`, which are
/// counted as omitted. An incumbent above it cannot be timed: no candidate remains.
pub(crate) fn within_workers(mut proposed: Proposed, workers: u32) -> Result<Proposed, Barren> {
    let total = proposed.candidates.len();
    let first = proposed.incumbent;

    if proposed.candidates[first].configuration.workers() > workers {
        return Err(Barren::NoCandidates {
            omitted: proposed.omitted + total - 1,
        });
    }

    let mut index = 0;
    let mut before = 0;
    proposed.candidates.retain(|candidate| {
        let keep = index == first || candidate.configuration.workers() <= workers;
        before += usize::from(keep && index < first);
        index += 1;
        keep
    });

    proposed.incumbent = before;
    proposed.omitted += total - proposed.candidates.len();

    Ok(proposed)
}

/// The shortlist of `subject` for an incumbent, bounded by `limit` and by the trial
/// worker ceiling `workers`.
pub(crate) fn shortlist_of(
    subject: &dyn Subject,
    incumbent: Candidate,
    bound: (usize, &[Hint], u32),
) -> Result<Shortlist, Barren> {
    let (limit, hints, workers) = bound;
    shortlist(
        within_workers(subject.proposals(incumbent)?, workers)?,
        (limit, hints),
    )
}
