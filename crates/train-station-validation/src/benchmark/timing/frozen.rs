//! Frozen descriptors use the ordinary repeat/block, calibration, and row/statistics owners.

use std::path::Path;
use std::sync::Barrier;
use std::time::Instant;

use super::row::{RowInput, row_from};
use super::session::{Session, verify_timed};
use super::{BlockRow, TimingJob, calibrated_iterations, pair_order, request};
use crate::ValidationError;
use crate::benchmark::preflight::comparison::Pairing;
use crate::worker::{CaseRequest, RunKind, TimedFacts, TimingScope, TimingTicket, WorkerOutcome};

const MAX_COLD_PROCESSES_PER_BLOCK: u32 = 32;

pub(super) fn one_repeat(
    job: &TimingJob<'_>,
    (item, repeat): (&crate::benchmark::scopes::WorkItem, u32),
    rows: &mut Vec<BlockRow>,
) -> Result<(), ValidationError> {
    if item.scope == TimingScope::ProcessCold {
        return process_cold(job, (item, repeat), rows);
    }
    let pairing = job.pairing.expect("frozen comparison owner");
    let directory = pairing.output.join("repeats").join(repeat.to_string());
    let count = item
        .exact
        .as_ref()
        .and_then(crate::benchmark::preflight::two_processes::count)
        .unwrap_or(1);
    let mut candidate = sessions(pairing, true, (&directory, count))?;
    let calibration = calibrated_iterations(&mut candidate[0].worker, job, (item, item.fanout))?;
    let mut reference = sessions(pairing, false, (&directory, count))?;
    for block in 0..job.budget.blocks() {
        let req = request(
            item,
            (calibration.iterations, job.budget.warmup(), item.fanout),
        );
        let reference_req = matched_reference(&req);
        let reference_first = pair_order(repeat, block, true) == "reference_candidate";
        let (outcome, reference_outcome) = if reference_first {
            let expected = execute_cohort(&mut reference, &reference_req)?;
            (execute_cohort(&mut candidate, &req)?, expected)
        } else {
            let observed = execute_cohort(&mut candidate, &req)?;
            (observed, execute_cohort(&mut reference, &reference_req)?)
        };
        let expected = with_clock(
            verify_timed(&reference_req, &reference_outcome)?,
            primary_clock(&reference_outcome),
        );
        let observed = verify_timed(&req, &outcome)?;
        if observed.output_bytes() != expected.output_bytes() {
            return Err(invalid(
                "paired engines published different output byte counts",
            ));
        }
        let mut row = row_from(RowInput {
            job,
            item,
            outcome: &outcome,
            index: (repeat, block),
            controller_ns: None,
            reference: Some(expected),
            wall_override: Some(primary_clock(&outcome)),
        });
        row.calibration = calibration.blocks.clone();
        if count > 1 {
            row.assumption.push_str("; simultaneous independent process cohort; primary block wall is the slowest completed process, each raw child retained");
        }
        rows.push(row);
    }
    for session in candidate.into_iter().chain(reference) {
        session.finish()?;
    }
    Ok(())
}

fn sessions(
    pairing: &Pairing,
    candidate: bool,
    (directory, count): (&Path, usize),
) -> Result<Vec<Session>, ValidationError> {
    (0..count)
        .map(|index| {
            let role_directory = directory.join(format!(
                "{}-process{index}",
                if candidate {
                    "candidate"
                } else {
                    pairing.comparator.engine_id()
                }
            ));
            std::fs::create_dir_all(&role_directory)
                .map_err(|error| ValidationError::process(error.to_string()))?;
            Session::spawn(pairing, candidate, &role_directory)
        })
        .collect()
}

fn execute_cohort(
    sessions: &mut [Session],
    request: &CaseRequest,
) -> Result<WorkerOutcome, ValidationError> {
    let barrier = Barrier::new(sessions.len());
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .iter_mut()
            .map(|session| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    session.execute(request)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| invalid("timed process cohort controller panicked"))?
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    results
        .into_iter()
        .max_by_key(primary_clock)
        .ok_or_else(|| invalid("timed process cohort is empty"))
}

fn process_cold(
    job: &TimingJob<'_>,
    (item, repeat): (&crate::benchmark::scopes::WorkItem, u32),
    rows: &mut Vec<BlockRow>,
) -> Result<(), ValidationError> {
    let pairing = job.pairing.expect("frozen comparison owner");
    let directory = pairing.output.join("repeats").join(repeat.to_string());
    let outer = request(item, (1, 0, item.fanout));
    let inner = invocation_request(&outer)?;
    let reference = matched_reference(&inner);
    let target = job.budget.min_block_ns();
    let (count, calibration) = if target == 0 {
        (1, Vec::new())
    } else {
        let (_, wall_ns) = cold_sample(pairing, true, (&directory.join("calibration"), &inner))?;
        (
            cold_sample_count(target, wall_ns),
            vec![super::CalibrationBlock {
                cycles: 1,
                warmup: 0,
                wall_ns,
            }],
        )
    };
    for block in 0..job.budget.blocks() {
        let parent = directory.join(format!("block{block}"));
        let candidate_block = || cold_block(pairing, (true, &inner), (&parent, count));
        let reference_block = || cold_block(pairing, (false, &reference), (&parent, count));
        let ((observed, wall), (expected, reference_wall)) =
            if pair_order(repeat, block, true) == "reference_candidate" {
                let expected = reference_block()?;
                (candidate_block()?, expected)
            } else {
                (candidate_block()?, reference_block()?)
            };
        let observed_facts = cold_facts(&observed);
        let expected = cold_facts(&expected);
        if observed_facts.output_bytes() != expected.output_bytes() {
            return Err(invalid(
                "paired cold engines published different output byte counts",
            ));
        }
        let mut row = row_from(RowInput {
            job,
            item,
            outcome: &observed,
            index: (repeat, block),
            controller_ns: Some(wall),
            reference: Some(with_clock(*expected, reference_wall)),
            wall_override: None,
        });
        row.warmup = 0;
        row.calibration.clone_from(&calibration);
        row.assumption
            .push_str("; controller clock is summed across fresh workers, one launch per call");
        rows.push(row);
    }
    Ok(())
}

fn cold_sample_count(target: u64, wall_ns: u64) -> u32 {
    ((target as f64 * super::BLOCK_HEADROOM / wall_ns.max(1) as f64).ceil() as u32)
        .clamp(1, MAX_COLD_PROCESSES_PER_BLOCK)
}

fn cold_block(
    pairing: &Pairing,
    (candidate, request): (bool, &CaseRequest),
    (directory, count): (&Path, u32),
) -> Result<(WorkerOutcome, u64), ValidationError> {
    let mut total_wall = 0u64;
    let mut total_kernel = 0u64;
    let mut first: Option<WorkerOutcome> = None;
    for sample in 0..count {
        let (outcome, wall) = cold_sample(
            pairing,
            candidate,
            (&directory.join(format!("sample{sample}")), request),
        )?;
        total_wall = total_wall.saturating_add(wall);
        let facts = cold_facts(&outcome);
        total_kernel = total_kernel.saturating_add(facts.kernel_ns());
        if let Some(first) = &first {
            if with_clock(*cold_facts(first), 0) != with_clock(*facts, 0)
                || cold_paths(first) != cold_paths(&outcome)
            {
                return Err(invalid("work receipts differ between fresh cold processes"));
            }
        } else {
            first = Some(outcome);
        }
    }
    let mut outcome = first.expect("cold block has at least one sample");
    let WorkerOutcome::Timed { facts, .. } = &mut outcome else {
        unreachable!("cold samples strictly admit timed outcomes")
    };
    *facts = with_clock(*facts, total_kernel).with_output(facts.output_bytes(), count);
    Ok((outcome, total_wall))
}

fn cold_facts(outcome: &WorkerOutcome) -> &TimedFacts {
    let WorkerOutcome::Timed { facts, .. } = outcome else {
        unreachable!("cold samples strictly admit timed outcomes")
    };
    facts
}

fn cold_paths(outcome: &WorkerOutcome) -> &[crate::worker::PathId] {
    let WorkerOutcome::Timed { paths, .. } = outcome else {
        unreachable!("cold samples strictly admit timed outcomes")
    };
    paths
}

fn cold_sample(
    pairing: &Pairing,
    candidate: bool,
    (directory, request): (&Path, &CaseRequest),
) -> Result<(WorkerOutcome, u64), ValidationError> {
    let directory = directory.join(if candidate {
        "candidate"
    } else {
        pairing.comparator.engine_id()
    });
    std::fs::create_dir_all(&directory)
        .map_err(|error| ValidationError::process(error.to_string()))?;
    let started = Instant::now();
    let mut session = Session::spawn(pairing, candidate, &directory)?;
    let result = session.execute_cold(request, started)?;
    session.finish()?;
    Ok(result)
}

/// ProcessCold is measured by the controller; the child owns one exact cold invocation.
pub(in crate::benchmark) fn invocation_request(
    original: &CaseRequest,
) -> Result<CaseRequest, ValidationError> {
    let ticket = original
        .timing()
        .ok_or_else(|| invalid("comparison has no lifecycle ticket"))?;
    if ticket.scope() != TimingScope::ProcessCold {
        return Ok(original.clone());
    }
    let inner = TimingTicket::new(TimingScope::ForwardCold, 1, ticket.workers())
        .with_warmup(0)
        .with_tracking(ticket.tracking())
        .with_pattern(ticket.pattern())
        .with_owners(ticket.owners())
        .with_shape(
            (ticket.rank_a(), ticket.dims_a()),
            (ticket.rank_b(), ticket.dims_b()),
        );
    let request = original
        .clone()
        .with_timing(inner)
        .with_run_kind(RunKind::Forward);
    if crate::worker::stages::StageSet::is_envelope(request.fixture()) {
        let stages = crate::worker::stages::StageSet::decode(
            request.fixture(),
            inner,
            crate::worker::ProtocolLimits::scaled(512 * 1024 * 1024),
        )?;
        stages.validate_request(&request)?;
    }
    Ok(request)
}

fn matched_reference(candidate: &CaseRequest) -> CaseRequest {
    if candidate
        .force_path()
        .is_some_and(|force| force.name().starts_with("arm-") || force.name().starts_with("cuda-"))
    {
        candidate.clone()
    } else {
        super::reference_request(candidate)
    }
}

fn primary_clock(outcome: &WorkerOutcome) -> u64 {
    let WorkerOutcome::Timed {
        facts, owner_walls, ..
    } = outcome
    else {
        unreachable!("session strictly admits timed outcomes")
    };
    owner_walls
        .iter()
        .copied()
        .max()
        .unwrap_or(facts.kernel_ns())
}

fn with_clock(facts: TimedFacts, clock: u64) -> TimedFacts {
    let flags = u8::from(facts.bandwidth_known())
        | (u8::from(facts.peak_known()) << 1)
        | (u8::from(facts.fence_observed()) << 2)
        | (u8::from(facts.work_skipped()) << 3)
        | (u8::from(facts.reused_ready()) << 4)
        | (u8::from(facts.debug_build()) << 5)
        | (u8::from(facts.materialized_inside()) << 6);
    TimedFacts::new(
        clock,
        (
            facts.flops(),
            facts.logical_bytes(),
            facts.issued_bytes(),
            facts.cache_bytes(),
        ),
    )
    .with_output(facts.output_bytes(), facts.iterations())
    .with_grant(facts.worker_budget(), facts.admitted_workers())
    .with_isa(facts.isa())
    .with_flags(flags)
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;
