//! Invocation-owned setup and warmup; immutable primitive constants live here.
use train_station::Tensor;

use super::{
    Call, Hold, TimingMutant, TimingPattern, TimingScope, TimingTicket, ValidationError,
    bind_explicit, build_graph, complete, finish_call, fresh_graph, invoke, materialize,
    materialize_call, work,
};
use crate::contract::operation_error;

pub(super) fn setup_hold(call: Call<'_>, ticket: TimingTicket) -> Result<Hold, ValidationError> {
    let scope = ticket.scope();
    let stage = if super::stages::StageSet::is_envelope(call.request.fixture()) {
        Some(
            super::stages::StageSet::decode(call.request.fixture(), ticket, super::stages::LIMITS)?
                .stages()[0]
                .clone(),
        )
    } else {
        None
    };

    let imported = if super::stages::StageSet::is_envelope(call.request.fixture())
        && matches!(
            scope,
            TimingScope::ForwardWarm | TimingScope::ForwardBackward
        ) {
        Some(
            call.literal
                .expect("admitted TSPF stage")
                .import_tracked(super::stages::LIMITS)?,
        )
    } else {
        None
    };

    let (mut prepared, leaves) = if let Some(imported) = imported {
        (imported.inputs, imported.leaves)
    } else {
        (
            match scope {
                TimingScope::ForwardWarm
                    if ticket.mutant() != TimingMutant::MaterializeInsideTimer =>
                {
                    materialize_call(call)?
                }
                TimingScope::ForwardBackward => materialize_call(call)?,
                _ => Vec::new(),
            },
            Vec::new(),
        )
    };

    if scope == TimingScope::ForwardBackward && leaves.is_empty() {
        track_inputs(&mut prepared, ticket)?;
    }

    let copy_dest = if call.request.operation_name() == "copy" && scope == TimingScope::ForwardWarm
    {
        match prepared.first() {
            Some(dest) => {
                let zeros = vec![0.0f32; dest.numel()];
                Some(Tensor::from_iter(zeros, dest.shape()).map_err(operation_error)?)
            }
            None => None,
        }
    } else {
        None
    };

    let alternate = if scope == TimingScope::ForwardWarm
        && matches!(
            ticket.pattern(),
            TimingPattern::AlternatingShape | TimingPattern::AlternatingEqualShape
        ) {
        if super::stages::StageSet::is_envelope(call.request.fixture()) {
            let stages = super::stages::StageSet::decode(
                call.request.fixture(),
                ticket,
                super::stages::LIMITS,
            )?;
            Some(
                stages.stages()[1]
                    .inputs()
                    .import_with(super::stages::LIMITS)?,
            )
        } else {
            let mut other = call.operands.to_vec();
            if ticket.pattern() == TimingPattern::AlternatingShape {
                for operand in &mut other {
                    if operand.shape.len() != 2 || operand.shape[0] == operand.shape[1] {
                        return Err(ValidationError::setup(
                            "alternating timing requires nonsquare rank-two inputs",
                        ));
                    }
                    operand.shape.swap(0, 1);
                }
            }
            Some(materialize(&other)?)
        }
    } else {
        None
    };

    let primitive = if prepared.is_empty() {
        None
    } else {
        crate::contract::PreparedTrainingPrimitives::new(
            call.request.operation_name(),
            call.request.attributes(),
            &prepared,
        )?
    };

    let mut hold = Hold {
        retire_leaf_gradients: call.literal.is_some_and(|fixture| {
            (scope == TimingScope::ForwardBackward && super::inputs::is_typed_exact(call.request))
                || super::equality::completes_mixed_floor(call.request, fixture)
                || super::equality::completes_div_trunc(call.request)
        }),
        executable: None,
        fusion: None,
        prepared,
        leaves,
        stage,
        primitive,
        alternate,
        next_alternate: false,
        retained: None,
        cached: None,
        seed: None,
        copy_dest,
    };

    if let Some((optimizer, _)) = crate::developer::optimizer::request(
        call.request.operation_name(),
        call.request.attributes(),
    ) {
        hold.fusion = Some(
            crate::developer::optimizer::definition(call.runtime, optimizer)
                .map_err(operation_error)?,
        );
    }

    if call.request.operation_name() == "graph_probe"
        && call.request.attributes() == [6, 0, 0, 0, 2, 0, 0, 0]
    {
        hold.fusion = Some(
            crate::developer::fusion::definition(call.runtime, hold.prepared[0].rank(), false)
                .map_err(operation_error)?,
        );
    }

    if let Some((producer, _)) = crate::developer::fusion::physical_request(
        call.request.operation_name(),
        call.request.attributes(),
    ) {
        hold.fusion = Some(
            crate::developer::fusion::physical_definition(call.runtime, &hold.prepared, producer)
                .map_err(operation_error)?,
        );
    }

    if let Some(words) = crate::developer::structured::request(
        call.request.operation_name(),
        call.request.attributes(),
    ) && (!crate::developer::structured::is_row_fixture_pattern(words[0])
        || !hold.prepared.is_empty())
    {
        let fusion = crate::developer::structured::definition(call.runtime, &hold.prepared, words)
            .map_err(operation_error)?;
        if words[1] == 2 {
            hold.executable = Some(
                call.runtime
                    .compile(&fusion, train_station::plan::CompileOptions::new())
                    .map_err(operation_error)?,
            );
        } else {
            hold.fusion = Some(fusion);
        }
    }

    bind_explicit(call, &mut hold)?;

    if ticket.pattern().is_planned() {
        if !matches!(
            scope,
            TimingScope::ForwardWarm | TimingScope::ForwardBackward
        ) {
            return Err(ValidationError::setup(
                "planned timing requires warm forward or forward/backward",
            ));
        }
        let outputs = invoke(call, &hold.prepared)?.0;
        hold.executable = Some(
            outputs
                .first()
                .ok_or_else(|| ValidationError::setup("planned timing needs an output"))?
                .executable()
                .map_err(operation_error)?,
        );
    }

    match scope {
        TimingScope::RetainedBackward => hold.retained = Some(build_graph(call, &[])?),
        TimingScope::ForwardBackward => hold.seed = Some(build_graph(call, &hold.prepared)?.seed),
        _ => {}
    }

    if ticket.mutant() == TimingMutant::ReuseReady {
        let outputs = invoke(call, &hold.prepared)?.0;
        let _ = complete(&outputs)?;
        hold.cached = Some(outputs);
    }

    for _ in 0..ticket.warmup() {
        let fresh = fresh_graph(call, scope)?;
        let fenced = work(call, ticket, (&mut hold, fresh.as_ref()))?;
        finish_call(ticket, (&hold, fenced))?;
    }

    Ok(hold)
}

pub(super) fn track_inputs(
    inputs: &mut [Tensor],
    ticket: TimingTicket,
) -> Result<(), ValidationError> {
    for (index, input) in inputs.iter_mut().enumerate() {
        if ticket.tracks(index) {
            *input = input.clone().requires_grad(true).map_err(operation_error)?;
        }
    }
    Ok(())
}
