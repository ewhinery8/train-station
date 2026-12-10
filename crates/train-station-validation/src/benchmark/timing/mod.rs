//! Fresh-process repeats. Statistics aggregate repeats of per-call block medians.

pub(super) mod timing_shape;

use std::time::Instant;

use crate::ValidationError;
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, TimedFacts, TimingScope, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

use super::TimingJob;
use super::scopes::WorkItem;
#[cfg(test)]
use timing_shape::{Observed, observe, shape_roofline};

pub(super) mod literal;

pub(super) mod literal_half;

pub(super) mod literal_half_remainder;

pub(in crate::benchmark) mod frozen;
mod session;

mod request;
pub(super) use request::{reference_request, request, ticket};

mod row;
use row::{RowInput, row_from};

#[cfg(test)]
pub(super) use timing_shape::{CALIBRATION_MARGIN, peak_of};

/// Upper bound on calibrated iterations per block.
const MAX_ITERATIONS: u64 = 1 << 22;
/// Calibration aims this far above `min_block_ns` so the timed block clears it.
const BLOCK_HEADROOM: f64 = 2.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct CalibrationBlock {
    pub cycles: u32,
    pub warmup: u16,
    pub wall_ns: u64,
}

#[derive(Debug)]
struct Calibration {
    iterations: u32,
    blocks: Vec<CalibrationBlock>,
}

pub(super) struct BlockRow {
    pub profile: String,
    pub warmup: u16,
    pub calibration: Vec<CalibrationBlock>,
    pub case_id: String,
    pub operation: String,
    pub scope: String,
    pub class_name: String,
    pub shape_class: String,
    pub inputs: Vec<(u8, [u32; 3])>,
    pub boolean: bool,
    pub tracking: u8,
    pub pattern: crate::worker::TimingPattern,
    pub attributes: Vec<u8>,
    pub path_ids: Vec<String>,
    pub workers: u32,
    /// Maximum selected candidate admission, zero when no path is known.
    pub team_size: u32,
    pub candidate_budget: u32,
    pub reference_budget: Option<u32>,
    pub reference_admission: Option<u32>,
    /// Uniform admission across every selected path; mixed teams stay unknown.
    pub uniform_workers: Option<u32>,
    pub repeat_index: u64,
    pub block_index: u64,
    pub ab_order: &'static str,
    pub iterations: u64,
    pub wall_ns: f64,
    pub kernel_ns: f64,
    pub overhead_ns: f64,
    pub status: String,
    pub reason: Option<String>,
    pub flops: u64,
    pub logical_bytes: u64,
    pub issued_bytes: u64,
    pub cache_bytes: u64,
    pub dram_bytes: u64,
    pub assumption: String,
    pub intensity: f64,
    pub attainable: f64,
    pub attainable_unit: String,
    pub fraction: f64,
    pub memory_level: String,
    pub bandwidth_known: bool,
    pub peak_known: bool,
    pub efficient: bool,
    pub scaling: Option<f64>,
    pub oracle_eligible: bool,
    pub oracle_reason: String,
    pub speed_eligible: bool,
    pub speed_reason: String,
    /// LibTorch block time divided by its calls.
    pub reference_ns_per_call: Option<f64>,
    /// Exact reference block clock and invocation count, retained for replay.
    pub reference_wall_ns: Option<u64>,
    pub reference_iterations: Option<u32>,
    pub record_id: String,
}

impl BlockRow {
    /// Block wall time divided by the calls it timed.
    #[inline]
    pub(super) fn ns_per_call(&self) -> f64 {
        self.wall_ns / self.iterations.max(1) as f64
    }
}

pub(super) struct Collected {
    pub(super) rows: Vec<BlockRow>,
    pub(super) failure: Option<ValidationError>,
}

pub(super) fn collect(job: TimingJob<'_>) -> Collected {
    let mut rows = Vec::new();
    for item in job.items {
        for repeat in 0..job.budget.repeats() {
            let first_row = rows.len();
            let result = if job.pairing.is_some() {
                frozen::one_repeat(&job, (item, repeat), &mut rows)
            } else if item.fanout != 0 {
                fanout(&job, item, repeat).map(|completed| rows.extend(completed))
            } else if item.scope == TimingScope::ProcessCold {
                process_cold(&job, item, repeat).map(|completed| rows.push(completed))
            } else {
                one_repeat(&job, (item, repeat), &mut rows)
            };
            if let Err(failure) = result {
                for row in &mut rows[first_row..] {
                    if row.status == "pass" {
                        row.status = "harness_error".into();
                        row.reason = Some(failure.to_string());
                    }
                    row.speed_eligible = false;
                }
                return Collected {
                    rows,
                    failure: Some(failure),
                };
            }
        }
    }

    Collected {
        rows,
        failure: None,
    }
}

fn one_repeat(
    job: &TimingJob<'_>,
    item_repeat: (&WorkItem, u32),
    rows: &mut Vec<BlockRow>,
) -> Result<(), ValidationError> {
    let (item, repeat) = item_repeat;
    let mut worker = spawn(job.candidate, WorkerRole::Candidate, item)?;
    worker.handshake(WorkerRole::Candidate)?;

    let Calibration {
        iterations,
        blocks: calibration,
    } = calibrated_iterations(&mut worker, job, (item, 0))?;

    let mut reference = match job.reference {
        Some(path) if reference_admitted(item) => {
            let mut worker = spawn(path, WorkerRole::Reference, item)?;
            worker.handshake(WorkerRole::Reference)?;
            Some(worker)
        }
        _ => None,
    };

    for block in 0..job.budget.blocks() {
        let req = request(item, (iterations, job.budget.warmup(), 0));
        let reference_first =
            pair_order(repeat, block, reference.is_some()) == "reference_candidate";

        let before = if reference_first {
            reference_block(reference.as_mut(), &req, item)?
        } else {
            None
        };

        let outcome = worker.execute(&req)?;

        let reference_facts = if reference_first {
            before
        } else {
            reference_block(reference.as_mut(), &req, item)?
        };

        let mut row = row_from(RowInput {
            job,
            item,
            outcome: &outcome,
            index: (repeat, block),
            controller_ns: None,
            reference: reference_facts,
            wall_override: None,
        });

        row.calibration = calibration.clone();
        rows.push(row);
    }

    worker.finish()?;
    if let Some(reference) = reference {
        reference.finish()?;
    }
    Ok(())
}

/// Rows paired with a reference worker: the generated forward and backward scopes. Refused cells
/// never reach the collector.
pub(super) fn reference_admitted(item: &WorkItem) -> bool {
    if item.case_id.starts_with("promotion-") {
        return item.fanout == 0
            && item.exact.as_ref().is_some_and(|request| {
                crate::Fixture::decode(request.fixture()).is_ok_and(|fixture| {
                    fixture.bases().first().is_some_and(|base| {
                        !crate::contract::libtorch_refusals::libtorch_refuses(
                            item.operation
                                .strip_suffix("_int")
                                .unwrap_or(item.operation),
                            base.dtype(),
                            item.scope != TimingScope::ForwardWarm,
                        )
                    })
                })
            });
    }

    matches!(
        item.scope,
        TimingScope::ForwardWarm
            | TimingScope::ForwardBackward
            | TimingScope::BackwardOnly
            | TimingScope::RetainedBackward
    )
}

fn reference_block(
    reference: Option<&mut IsolatedWorker>,
    request: &CaseRequest,
    item: &WorkItem,
) -> Result<Option<TimedFacts>, ValidationError> {
    let Some(reference) = reference else {
        return Ok(None);
    };

    match reference.execute(&reference_request(request))? {
        WorkerOutcome::Timed { facts, .. } => Ok(Some(facts)),
        WorkerOutcome::Failure { message, .. } => Err(crate::ValidationError::new(
            crate::ValidationErrorKind::Setup,
            format!(
                "timed reference failed for {} {}: {message}",
                item.case_id,
                item.scope.as_str()
            ),
        )),
        _ => Err(crate::ValidationError::new(
            crate::ValidationErrorKind::Setup,
            format!(
                "timed reference returned no facts for {} {}",
                item.case_id,
                item.scope.as_str()
            ),
        )),
    }
}

fn pair_order(repeat: u32, block: u32, has_reference: bool) -> &'static str {
    if !has_reference {
        "candidate_only"
    } else if (repeat + block).is_multiple_of(2) {
        "candidate_reference"
    } else {
        "reference_candidate"
    }
}

fn process_cold(
    job: &TimingJob<'_>,
    item: &WorkItem,
    repeat: u32,
) -> Result<BlockRow, ValidationError> {
    let started = Instant::now();
    let mut worker = spawn(job.candidate, WorkerRole::Candidate, item)?;
    worker.handshake(WorkerRole::Candidate)?;
    let outcome = worker.execute(&request(item, (1, 0, 0)))?;
    let controller_ns = started.elapsed().as_nanos() as u64;
    worker.finish()?;

    Ok(row_from(RowInput {
        job,
        item,
        outcome: &outcome,
        index: (repeat, 0),
        controller_ns: Some(controller_ns),
        reference: None,
        wall_override: None,
    }))
}

fn fanout(
    job: &TimingJob<'_>,
    item: &WorkItem,
    repeat: u32,
) -> Result<Vec<BlockRow>, ValidationError> {
    let owners = if item.fanout == u32::MAX {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    } else {
        item.fanout.max(1) as usize
    } as u32;

    let mut worker = spawn(job.candidate, WorkerRole::Candidate, item)?;
    worker.handshake(WorkerRole::Candidate)?;
    let iterations = calibrated_iterations(&mut worker, job, (item, owners))?.iterations;
    let outcome = worker.execute(&request(item, (iterations, job.budget.warmup(), owners)))?;
    worker.finish()?;

    let walls = match &outcome {
        WorkerOutcome::Timed { owner_walls, .. } if !owner_walls.is_empty() => owner_walls.clone(),
        WorkerOutcome::Timed { facts, .. } => vec![facts.kernel_ns()],
        _ => vec![0],
    };

    Ok(walls
        .iter()
        .enumerate()
        .map(|(block, &wall_ns)| {
            row_from(RowInput {
                job,
                item,
                outcome: &outcome,
                index: (repeat, block as u32),
                controller_ns: None,
                reference: None,
                wall_override: Some(wall_ns),
            })
        })
        .collect())
}

/// Iterations for one block of at least `min_block_ns`, fitted from calibration
/// blocks (warmup ≥ 1) of the same scope and owner count. Cold tickets retain
/// cold runtime/import lifecycle work during both calibration and warmup.
fn calibrated_iterations(
    worker: &mut IsolatedWorker,
    job: &TimingJob<'_>,
    spec: (&WorkItem, u32),
) -> Result<Calibration, ValidationError> {
    let (item, owners) = spec;
    let mut history = Vec::new();
    let target = job.budget.min_block_ns();

    if target == 0 {
        return Ok(Calibration {
            iterations: 1,
            blocks: history,
        });
    }

    let warmup = job.budget.warmup().max(1);
    let mut iterations = 1u64;

    for _ in 0..5 {
        let calls = u32::try_from(iterations).unwrap_or(u32::MAX);
        let request = request(item, (calls, warmup, owners));
        let outcome = worker.execute(&request)?;

        let block = match &outcome {
            WorkerOutcome::Timed {
                facts, owner_walls, ..
            } => owner_walls
                .iter()
                .copied()
                .min()
                .unwrap_or(facts.kernel_ns()),
            _ => {
                return Ok(Calibration {
                    iterations: calls,
                    blocks: history,
                });
            }
        };

        history.push(CalibrationBlock {
            cycles: calls,
            warmup,
            wall_ns: block,
        });

        let per_call = (block as f64 / iterations as f64).max(1.0);
        let fitted =
            ((target as f64 * BLOCK_HEADROOM / per_call).ceil() as u64).min(MAX_ITERATIONS);

        if block >= target || iterations >= MAX_ITERATIONS {
            return Ok(Calibration {
                iterations: u32::try_from(fitted.max(iterations)).unwrap_or(u32::MAX),
                blocks: history,
            });
        }

        iterations = fitted.clamp(iterations * 2, MAX_ITERATIONS);
    }

    Ok(Calibration {
        iterations: u32::try_from(iterations).unwrap_or(u32::MAX),
        blocks: history,
    })
}

fn spawn(
    binary: &std::path::Path,
    role: WorkerRole,
    item: &WorkItem,
) -> Result<IsolatedWorker, ValidationError> {
    let limits = if crate::worker::is_literal_binary_row(item.operation, item.literal.is_some()) {
        crate::worker::LITERAL_BINARY_TIMING_LIMITS
    } else {
        crate::worker::ProtocolLimits::DEFAULT
    };

    let settings = WorkerSettings::new(
        WorkerSettings::DEFAULT.thread_count(),
        WorkerSettings::DEFAULT.math_mode(),
        limits,
    )
    .with_timeout_milliseconds(120_000);

    let config = WorkerConfiguration::new(role, BackendKind::Cpu, settings)?;
    IsolatedWorker::spawn(binary, config)
}

pub(super) use super::statistics::{
    bootstrap, bootstrap_upper, fill_scaling, paired_repeat_ratios, repeat_medians,
};

#[cfg(test)]
mod tests;
