//! Actual invocation, backward and completion pipeline; receipt bits follow success.

use std::hint::black_box;

use train_station::{BackwardOptions, Tensor};

use super::{
    Call, CandidateCall, Graph, IterationReceipt, TimingScope, TimingTicket, backward_scope,
    byte_len, materialize_call, track_inputs,
};
use crate::ValidationError;
use crate::contract::operation_error;

/// Invokes the candidate. Empty `prepared` materializes host leaves here.
pub(super) fn invoke(
    call: Call<'_>,
    prepared: &[Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>, IterationReceipt), ValidationError> {
    invoke_planned(call, prepared, (None, None, None))
}

pub(super) fn invoke_planned(
    call: Call<'_>,
    prepared: &[Tensor],
    bound: (
        Option<&std::sync::Arc<train_station::plan::Executable>>,
        Option<&train_station::plan::Fusion>,
        Option<&crate::contract::PreparedTrainingPrimitives>,
    ),
) -> Result<(Vec<Tensor>, Vec<Tensor>, IterationReceipt), ValidationError> {
    let mut built = Vec::new();
    let mut materialized = false;

    if prepared.is_empty() {
        built = materialize_call(call)?;
        let scope = call.request.timing().map(TimingTicket::scope);
        if scope == Some(TimingScope::ForwardWarm) {
            materialized = !built.is_empty();
        }
        if backward_scope(scope) {
            track_inputs(
                &mut built,
                call.request.timing().expect("backward timing ticket"),
            )?;
        }
    }

    let inputs = if prepared.is_empty() {
        &built
    } else {
        prepared
    };

    let outputs = if let Some(primitive) = bound.2 {
        primitive.apply(inputs)?
    } else if let Some(fusion) = bound.1 {
        if let Some(words) = crate::developer::structured::request(
            call.request.operation_name(),
            call.request.attributes(),
        ) {
            let references: Vec<_> = inputs.iter().collect();
            let outputs = if words[1] == 0 {
                fusion.apply_unfused(call.runtime, &references)
            } else {
                fusion.apply(call.runtime, &references)
            }
            .map_err(operation_error)?;
            crate::developer::structured::timed_outputs(outputs, words)
        } else if let Some((_, optimized)) = crate::developer::optimizer::request(
            call.request.operation_name(),
            call.request.attributes(),
        ) {
            let refs: Vec<_> = inputs.iter().collect();
            let outputs = if optimized {
                fusion.apply(call.runtime, &refs)
            } else {
                fusion.apply_unfused(call.runtime, &refs)
            }
            .map_err(operation_error)?;
            vec![
                crate::developer::optimizer::concatenate_outputs(outputs)
                    .map_err(operation_error)?,
            ]
        } else if let Some((_, optimized)) = crate::developer::fusion::physical_request(
            call.request.operation_name(),
            call.request.attributes(),
        ) {
            let refs: Vec<_> = inputs.iter().collect();
            if optimized {
                fusion.apply(call.runtime, &refs)
            } else {
                fusion.apply_unfused(call.runtime, &refs)
            }
            .map_err(operation_error)?
        } else {
            let [left, right] = inputs else {
                return Err(ValidationError::setup("bound fusion requires two operands"));
            };
            let third = explicit_third(call, (left, right))?;
            fusion
                .apply(call.runtime, &[left, right, &third])
                .map_err(operation_error)?
        }
    } else if let Some(executable) = bound.0 {
        if let Some(words) = crate::developer::structured::request(
            call.request.operation_name(),
            call.request.attributes(),
        ) {
            let references: Vec<_> = inputs.iter().collect();
            let outputs = executable.apply(&references).map_err(operation_error)?;
            return Ok((
                crate::developer::structured::timed_outputs(outputs, words),
                built,
                IterationReceipt::forward(materialized),
            ));
        }
        let compiled = crate::developer::fusion::compiled_request(
            call.request.operation_name(),
            call.request.attributes(),
        )
        .is_some_and(|(_, path)| path >= 2);
        if compiled {
            match inputs {
                [left, right, third] => executable.apply(&[left, right, third]),
                [left, right] => {
                    let third = explicit_third(call, (left, right))?;
                    executable.apply(&[left, right, &third])
                }
                _ => {
                    return Err(ValidationError::setup(
                        "compiled probe requires two or three operands",
                    ));
                }
            }
            .map_err(operation_error)?
        } else {
            match inputs {
                [] => executable.run(call.runtime, &[]),
                [input] => executable.run(call.runtime, &[input]),
                [left, right] => executable.run(call.runtime, &[left, right]),
                inputs => executable.run(call.runtime, &inputs.iter().collect::<Vec<_>>()),
            }
            .map_err(operation_error)?
        }
    } else if let Some(words) = crate::developer::structured::request(
        call.request.operation_name(),
        call.request.attributes(),
    )
    .filter(|words| crate::developer::structured::is_row_fixture_pattern(words[0]))
    {
        let outputs = crate::developer::structured::apply_outputs(call.runtime, inputs, words)
            .map_err(operation_error)?;
        crate::developer::structured::timed_outputs(outputs, words)
    } else {
        call.registry.invoke(CandidateCall {
            name: call.request.operation_name(),
            version: call.request.semantic_version(),
            attributes: call.request.attributes(),
            inputs,
        })?
    };

    Ok((outputs, built, IterationReceipt::forward(materialized)))
}

/// Third operand of the explicit `(x + y) * z` probes: `x` itself, or the compiled
/// probe's derived view. Built inside the timed call for every path alike.
fn explicit_third(
    call: Call<'_>,
    (left, right): (&Tensor, &Tensor),
) -> Result<Tensor, ValidationError> {
    match crate::developer::fusion::compiled_request(
        call.request.operation_name(),
        call.request.attributes(),
    ) {
        Some((mode, _)) => {
            crate::developer::fusion::compiled_operand(mode, left, right).map_err(operation_error)
        }
        None => Ok(left.clone()),
    }
}

/// Binds the retained definition or compiled artifact of an explicit probe, outside timing.
pub(super) fn bind_explicit(call: Call<'_>, hold: &mut super::Hold) -> Result<(), ValidationError> {
    let Some((mode, path)) = crate::developer::fusion::compiled_request(
        call.request.operation_name(),
        call.request.attributes(),
    ) else {
        return Ok(());
    };

    if path == 0 {
        return Ok(());
    }

    if crate::developer::cuda::chain_path(path) {
        let rank = call
            .operands
            .first()
            .map_or(1, |operand| operand.shape.len());
        let executable = crate::developer::cuda::chain_compile(call.runtime, path, rank)
            .map_err(operation_error)?;
        if path == crate::developer::cuda::CHAIN_TUNED {
            // Explicit preparation (fenced device trials) on the held inputs, outside the clock.
            let refs: Vec<&Tensor> = hold.prepared.iter().collect();
            call.runtime
                .prepare(&executable, &refs)
                .map_err(operation_error)?;
        }
        hold.executable = Some(executable);
    } else if path >= 2 {
        hold.executable = Some(
            crate::developer::fusion::compile_path(call.runtime, (mode, path))
                .map_err(operation_error)?,
        );
    } else {
        hold.fusion = Some(
            crate::developer::fusion::compiled_definition(call.runtime, mode)
                .map_err(operation_error)?,
        );
    }

    Ok(())
}

/// Recorded forward, realized, plus its output-sized seed; all outside timing.
pub(super) fn build_graph(call: Call<'_>, prepared: &[Tensor]) -> Result<Graph, ValidationError> {
    let imported =
        if prepared.is_empty() && super::stages::StageSet::is_envelope(call.request.fixture()) {
            let stages = super::stages::StageSet::decode(
                call.request.fixture(),
                call.request.timing().expect("stage ticket"),
                super::stages::LIMITS,
            )?;
            Some(
                stages.stages()[0]
                    .inputs()
                    .import_tracked(super::stages::LIMITS)?,
            )
        } else {
            None
        };

    let (mut outputs, inputs, leaves) = if let Some(imported) = imported {
        let (outputs, _, _) = invoke(call, &imported.inputs)?;
        (outputs, imported.inputs, imported.leaves)
    } else {
        let (outputs, inputs, _) = invoke(call, prepared)?;
        (outputs, inputs, Vec::new())
    };

    let row_profile = crate::developer::structured::request(
        call.request.operation_name(),
        call.request.attributes(),
    )
    .is_some_and(|words| crate::developer::structured::is_row_fixture_pattern(words[0]));

    let output = if row_profile {
        let terminal = crate::developer::structured::timed_terminal(
            call.request.operation_name(),
            call.request.attributes(),
        );
        if terminal >= outputs.len() {
            return Err(ValidationError::setup("fresh graph missing output"));
        }
        outputs.remove(terminal)
    } else {
        outputs
            .pop()
            .ok_or_else(|| ValidationError::setup("fresh graph missing output"))?
    };

    output.eval().map_err(operation_error)?;

    let signed_training = crate::worker::training_timing::handles(call.request.operation_name())
        || crate::developer::structured::request(
            call.request.operation_name(),
            call.request.attributes(),
        )
        .is_some_and(|words| crate::developer::structured::is_row_fixture_pattern(words[0]));

    let explicit_seed = if super::stages::StageSet::is_envelope(call.request.fixture()) {
        let stages = super::stages::StageSet::decode(
            call.request.fixture(),
            call.request.timing().expect("stage ticket"),
            super::stages::LIMITS,
        )?;
        let fixture = stages.stages()[0].seed().ok_or_else(|| {
            ValidationError::setup("TSPF backward requires an explicit typed cotangent")
        })?;
        let seed = fixture.import_with(super::stages::LIMITS)?.remove(0);
        if seed.dtype() != output.dtype()
            || seed.shape() != output.shape()
            || seed.device().identity() != output.device().identity()
        {
            return Err(ValidationError::setup(
                "TSPF cotangent metadata differs from terminal output",
            ));
        }
        Some(seed)
    } else {
        None
    };

    let seed = if let Some(seed) = explicit_seed {
        seed
    } else {
        let seed = if let Some(seed) = call.request.seed() {
            crate::worker::serve::output_seed(std::slice::from_ref(&output), seed)
        } else if output.dtype().identity() == train_station::F64_DTYPE.identity() {
            Tensor::from_iter(std::iter::repeat_n(1.0f64, output.numel()), output.shape())
                .map_err(operation_error)
        } else if signed_training {
            Tensor::from_iter(
                (0..output.numel()).map(|index| ((index % 7) as f32 - 3.0) * 0.125),
                output.shape(),
            )
            .map_err(operation_error)
        } else {
            Tensor::from_iter(std::iter::repeat_n(1.0f32, output.numel()), output.shape())
                .map_err(operation_error)
        }?;
        if call.request.seed().is_some() {
            let wrong_half_width = matches!(output.dtype().name(), "f16" | "bf16")
                && call.request.seed().expect("explicit seed").bytes().len() != output.numel() * 4;
            if wrong_half_width || seed.dtype() != output.dtype() || seed.shape() != output.shape()
            {
                return Err(ValidationError::setup(
                    "explicit timed cotangent differs from output",
                ));
            }
            seed
        } else {
            seed.cast(output.dtype()).map_err(operation_error)?
        }
    };

    seed.eval().map_err(operation_error)?;
    let graph = Graph {
        output,
        projections: if row_profile { outputs } else { Vec::new() },
        inputs,
        leaves,
        seed,
    };

    // Completion and ownership of extra requested primals belong to graph setup,
    // outside backward clocks. Ordinary/legacy calls still return one selected output.
    for projection in &graph.projections {
        projection.eval().map_err(operation_error)?;
    }

    Ok(graph)
}

pub(super) fn run_backward(
    graph: (&Tensor, &Tensor),
    retain: bool,
) -> Result<IterationReceipt, ValidationError> {
    let (output, seed) = graph;
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed.clone())
                .with_retain(retain),
        )
        .map_err(operation_error)?;

    Ok(IterationReceipt::backward())
}

pub(super) fn grads_of(inputs: &[Tensor]) -> Vec<Tensor> {
    inputs.iter().filter_map(Tensor::grad).collect()
}

/// Completion fence: realize every tensor, then observe its address span.
///
/// The span is layout metadata, not a host copy. It matches the reference
/// `data_ptr` fence: both keep the eager result live and neither reads the
/// payload.
pub(super) fn complete(tensors: &[Tensor]) -> Result<(u64, IterationReceipt), ValidationError> {
    complete_with(tensors, evaluate)
}

/// The evaluator's receipt proves evaluation occurred; observing an address alone
/// cannot certify deferred work. Empty completion requires no payload evaluation.
pub(super) fn complete_with(
    tensors: &[Tensor],
    evaluate: impl Fn(&Tensor) -> Result<IterationReceipt, ValidationError>,
) -> Result<(u64, IterationReceipt), ValidationError> {
    let mut acc = tensors.len() as u64;
    let mut evaluated = true;

    for tensor in tensors {
        evaluated &= evaluate(tensor)?.evaluation_observed();
        acc ^= byte_len(tensor);
        black_box(tensor.layout().address_span());
    }

    Ok((acc, IterationReceipt::completion(evaluated)))
}

#[inline]
fn evaluate(tensor: &Tensor) -> Result<IterationReceipt, ValidationError> {
    tensor.eval().map_err(operation_error)?;
    Ok(IterationReceipt::evaluated())
}
