use std::hint::black_box;

use train_station::{Runtime, Tensor};

use super::timed_paths::{facts, granted_workers};
use super::wire::{TimingMutant, TimingPattern, TimingScope, TimingTicket};
use super::{CandidateCall, CandidateRegistry, CaseRequest, WorkerOutcome};
use crate::ValidationError;
use crate::contract::operation_error;

pub(crate) mod clock;
mod construction;
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use construction::smoke_request as construction_smoke_request;
mod owners;
mod stage_admission;
pub(crate) mod stages;
mod stateful;
#[cfg(test)]
mod tests;
use clock::Clock;
pub(crate) use stateful::{is_prepared_stateful, prepared_literal};
mod proof;
use proof::completed_outcome;

mod runtime;
#[cfg(test)]
use runtime::runtime_for;
use runtime::runtime_for_providers;

mod inputs;

mod receipt;
use receipt::{BlockReceipt, IterationReceipt, RequiredWork};

mod completion;
#[cfg(test)]
use completion::finish_with_leaves;
use completion::{Iteration, byte_len, finish, finish_call};

mod pipeline;
use pipeline::{
    bind_explicit, build_graph, complete, grads_of, invoke, invoke_planned, run_backward,
};

use inputs::{Operand, materialize, operands_from};
mod equality;
use equality::candidate_fixture;
#[cfg(test)]
pub(super) use equality::literal_binary_fixture;
pub(crate) use equality::{
    LITERAL_BINARY_TIMING_LIMITS, is_exact_literal_binary, is_literal_binary_row,
};
#[cfg(feature = "libtorch-reference")]
pub(super) use equality::{completes_div_trunc, completes_half_floor, completes_mixed_floor};
#[cfg(feature = "libtorch-reference")]
pub(super) use equality::{is_opt_in_literal_row, native_fixture};
#[cfg(feature = "libtorch-reference")]
#[cfg(feature = "libtorch-reference")]
pub(super) use inputs::{
    bool_operands, complex_fixture, convolution_shapes, half_fixture, integer_operands,
    literal_matmul_fixture, literal_workload_fixture, wide_operands,
};

#[cfg(all(test, feature = "libtorch-reference"))]
pub(super) use inputs::{literal_mlp_request, literal_test_request};

use owners::{OwnerJob, concurrent_owners, owner_block};

struct Graph {
    output: Tensor,
    /// Additional requested new-row primals, owned outside backward clocks.
    projections: Vec<Tensor>,
    inputs: Vec<Tensor>,
    leaves: Vec<Option<Tensor>>,
    seed: Tensor,
}

#[derive(Clone, Copy)]
struct Call<'a> {
    registry: &'a CandidateRegistry,
    request: &'a CaseRequest,
    runtime: &'a Runtime,
    operands: &'a [Operand],
    literal: Option<&'a crate::Fixture>,
}

fn materialize_call(call: Call<'_>) -> Result<Vec<Tensor>, ValidationError> {
    match call.literal {
        Some(fixture) => fixture.import_with(stages::input_limits(call.request)),
        None if stages::StageSet::is_envelope(call.request.fixture()) => {
            let stages = stages::StageSet::decode(
                call.request.fixture(),
                call.request.timing().expect("stage ticket"),
                stages::LIMITS,
            )?;
            stages.stages()[0].inputs().import_with(stages::LIMITS)
        }
        None => materialize(call.operands),
    }
}

/// Untimed state built before the block: prepared inputs, graphs, and seeds.
struct Hold {
    retire_leaf_gradients: bool,
    executable: Option<std::sync::Arc<train_station::plan::Executable>>,
    fusion: Option<train_station::plan::Fusion>,
    prepared: Vec<Tensor>,
    leaves: Vec<Option<Tensor>>,
    stage: Option<stages::Stage>,
    primitive: Option<crate::contract::PreparedTrainingPrimitives>,
    alternate: Option<Vec<Tensor>>,
    next_alternate: bool,
    retained: Option<Graph>,
    cached: Option<Vec<Tensor>>,
    seed: Option<Tensor>,
    /// Zero-filled `copy_` destination, allocated before the clock.
    copy_dest: Option<Tensor>,
}

mod snapshot;
pub(crate) use snapshot::{fixture_snapshot, stage_snapshot};

pub(super) fn execute(
    registry: &CandidateRegistry,
    request: &CaseRequest,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("timed dispatch missing ticket"))?;

    if Clock::for_request(request) == Clock::Disabled && ticket.scope() == TimingScope::ProcessCold
    {
        return Err(ValidationError::setup(
            "process_cold proof requires a controller-owned fresh process and exit receipt",
        ));
    }
    if Clock::for_request(request) == Clock::Disabled && request.seed().is_some() {
        return Err(ValidationError::setup(
            "lifecycle proof requires the owning recipe's shared cotangent",
        ));
    }
    if let Some(prepared) = prepared_literal(request)? {
        return execute(registry, &prepared);
    }

    let stages = if stages::StageSet::is_envelope(request.fixture()) {
        let stages = stages::StageSet::decode(request.fixture(), ticket, stages::LIMITS)?;
        stages.validate_request(request)?;
        Some(stages)
    } else {
        None
    };

    if let Some(stages) = &stages
        && construction::handles(request)
    {
        return construction::run(request, stages);
    }
    if let Some(stages) = &stages
        && is_prepared_stateful(request)
    {
        return stateful::run(request, stages);
    }

    let literal = match &stages {
        Some(stages) => Some(stages.stages()[0].inputs().clone()),
        None => candidate_fixture(request, ticket)?,
    };
    let operands = if literal.is_some() {
        Vec::new()
    } else {
        operands_from(registry, request, ticket)?
    };

    if ticket.scope() == TimingScope::ForwardCold {
        return owners::cold_blocks(registry, request, (ticket, &operands, literal.as_ref()));
    }

    if ticket.owners() > 1 {
        return concurrent_owners(OwnerJob {
            registry,
            request,
            ticket,
            operands: &operands,
            literal: literal.as_ref(),
        });
    }

    let runtime = runtime::runtime_for_request(
        request,
        (
            crate::developer::fusion::request(request.operation_name(), request.attributes()),
            crate::developer::optimizer::request(request.operation_name(), request.attributes())
                .map(|request| request.0),
            crate::developer::fusion::compiled_request(
                request.operation_name(),
                request.attributes(),
            )
            .map(|(_, path)| path)
            .or_else(|| crate::developer::cuda::request(request))
            .or_else(|| {
                crate::developer::device::request(request.operation_name(), request.attributes())
                    .then_some(crate::developer::device::PATH)
            }),
        ),
    )?;

    let call = Call {
        registry,
        request,
        runtime: &runtime,
        operands: &operands,
        literal: literal.as_ref(),
    };

    if request.run_kind() == crate::worker::RunKind::DispatchProof {
        let (block, publications) = runtime.enter(|| owners::observed_block(call, ticket, None))?;
        return completed_outcome(request, (block, publications), vec![ticket.iterations()]);
    }

    let block = runtime.enter(|| owner_block(call, ticket, None))?;
    Ok(WorkerOutcome::Timed {
        facts: facts(ticket, &block),
        owner_walls: Vec::new(),
        paths: block.paths.ids,
    })
}

mod preparation;
use preparation::{setup_hold, track_inputs};

/// One wall-clock block; only local receipt aggregation accompanies real work.
fn timed_block(
    call: Call<'_>,
    ticket: TimingTicket,
    hold: &mut Hold,
) -> Result<(u64, u8), ValidationError> {
    let required = RequiredWork::for_scope(ticket.scope());
    let mut observed = BlockReceipt::new();
    let started = Clock::for_request(call.request).start();

    for _ in 0..ticket.iterations() {
        let fenced = work(call, ticket, (hold, None))?;
        observed.include(finish_call(ticket, (hold, fenced))?, required);
    }

    let elapsed = Clock::elapsed(started);
    let flags = if Clock::for_request(call.request) == Clock::Disabled {
        observed.proof_flags()
    } else {
        observed.flags()
    };

    Ok((black_box(elapsed), flags))
}

/// Each fresh forward graph and seed is built outside the backward-only clock.
fn segmented_block(
    call: Call<'_>,
    ticket: TimingTicket,
    hold: &mut Hold,
) -> Result<(u64, u8), ValidationError> {
    let mut total = 0u64;
    let mut observed = BlockReceipt::new();
    let required = RequiredWork::for_scope(ticket.scope());

    for _ in 0..ticket.iterations() {
        let graph = build_graph(call, &[])?;
        let started = Clock::for_request(call.request).start();
        let fenced = work(call, ticket, (hold, Some(&graph)))?;
        observed.include(finish(ticket.mutant(), fenced)?, required);
        total = total.saturating_add(Clock::elapsed(started));
        drop(graph);
    }

    let flags = if Clock::for_request(call.request) == Clock::Disabled {
        observed.proof_flags()
    } else {
        observed.flags()
    };

    Ok((black_box(total), flags))
}

fn fresh_graph(call: Call<'_>, scope: TimingScope) -> Result<Option<Graph>, ValidationError> {
    if scope == TimingScope::BackwardOnly {
        build_graph(call, &[]).map(Some)
    } else {
        Ok(None)
    }
}

/// Runs real scope work; receipts are returned by invocation/backward helpers.
fn work(
    call: Call<'_>,
    ticket: TimingTicket,
    state: (&mut Hold, Option<&Graph>),
) -> Result<Iteration, ValidationError> {
    let (hold, fresh) = state;

    match ticket.mutant() {
        TimingMutant::SkipWork => {
            return Ok(Iteration::new(Vec::new(), IterationReceipt::default()));
        }
        TimingMutant::ReuseReady => {
            return Ok(Iteration::new(
                hold.cached.clone().unwrap_or_default(),
                IterationReceipt::reused(),
            ));
        }
        _ => {}
    }

    if call.request.operation_name() == "copy"
        && ticket.scope() == TimingScope::ForwardWarm
        && let Some(dest) = hold.copy_dest.as_mut()
        && let Some(source) = hold.prepared.get(1)
    {
        dest.copy_(source).map_err(operation_error)?;
        return Ok(Iteration::new(
            vec![dest.clone()],
            IterationReceipt::forward(false),
        ));
    }

    match ticket.scope() {
        TimingScope::BackwardOnly => {
            let graph = fresh
                .ok_or_else(|| ValidationError::setup("backward_only missing a fresh graph"))?;

            let receipt = run_backward((&graph.output, &graph.seed), false)?;
            Ok(Iteration::new(
                proof::gradients(&graph.inputs, &graph.leaves),
                receipt,
            ))
        }
        TimingScope::RetainedBackward => {
            let graph = hold
                .retained
                .as_ref()
                .ok_or_else(|| ValidationError::setup("retained graph missing"))?;

            for input in graph.leaves.iter().flatten().chain(graph.inputs.iter()) {
                input.zero_grad().map_err(operation_error)?;
            }

            let receipt = run_backward((&graph.output, &graph.seed), true)?;
            Ok(Iteration::new(
                proof::gradients(&graph.inputs, &graph.leaves),
                receipt,
            ))
        }
        TimingScope::ForwardBackward => {
            if let Some(stage) = &hold.stage {
                hold.prepared = stage.rebind(&hold.prepared, &hold.leaves)?;
            }

            let seed = hold
                .seed
                .as_ref()
                .ok_or_else(|| ValidationError::setup("seed missing"))?;

            completion::reset_before_call(call.request, &hold.prepared)?;
            for leaf in hold.leaves.iter().flatten() {
                leaf.zero_grad().map_err(operation_error)?;
            }

            let (mut outputs, _, mut receipt) = invoke_planned(
                call,
                &hold.prepared,
                (
                    hold.executable.as_ref(),
                    hold.fusion.as_ref(),
                    hold.primitive.as_ref(),
                ),
            )?;

            let terminal = crate::developer::structured::timed_terminal(
                call.request.operation_name(),
                call.request.attributes(),
            );

            let output = outputs
                .get(terminal)
                .ok_or_else(|| ValidationError::setup("backward missing output"))?;

            receipt.merge(run_backward((output, seed), false)?);
            outputs.extend(proof::gradients(&hold.prepared, &hold.leaves));
            Ok(Iteration::new(outputs, receipt))
        }
        TimingScope::ProcessCold | TimingScope::ForwardWarm | TimingScope::ForwardCold => {
            let prepared = if hold.next_alternate {
                hold.alternate.as_deref().unwrap_or(&hold.prepared)
            } else {
                &hold.prepared
            };

            if hold.alternate.is_some() {
                hold.next_alternate = !hold.next_alternate;
            }

            let (tensors, _, receipt) = invoke_planned(
                call,
                prepared,
                (
                    hold.executable.as_ref(),
                    hold.fusion.as_ref(),
                    hold.primitive.as_ref(),
                ),
            )?;
            Ok(Iteration::new(tensors, receipt))
        }
    }
}

fn backward_scope(scope: Option<TimingScope>) -> bool {
    matches!(
        scope,
        Some(TimingScope::ForwardBackward)
            | Some(TimingScope::BackwardOnly)
            | Some(TimingScope::RetainedBackward)
    )
}
