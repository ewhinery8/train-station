//! Fresh save capture and replay of a compiled compositional derivative schedule.
use std::sync::Arc;

use crate::consist::Consist;
use crate::gradtrack::{
    DifferentiationVTable, InputGradient, RequestedInputs, RequestedVjp, SaveKind,
    SaveRequirements, SaveSet, SavedAttributes, SavedOrigin, SavedValue,
};
use crate::plan::{Executable, Fusion};
use crate::{Tensor, TensorError};

const RULE: DifferentiationVTable = DifferentiationVTable {
    save: SaveRequirements::NONE,
    edges: SaveSet::all(usize::MAX),
    vjp: legacy,
    can_defer: || true,
    higher: None,
    requested_save: None,
    requested_vjp: Some(backward),
};

pub(in crate::plan) fn record(
    artifact: &Arc<Executable>,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
) {
    let source = &artifact
        .plan
        .compiled()
        .expect("compiled training")
        .definition;
    let training = source.training.as_ref().expect("derivative schedule");

    let saved: Consist<_> = inputs
        .iter()
        .enumerate()
        .filter_map(|(ordinal, input)| {
            let origin = SavedOrigin::input(ordinal);
            if training
                .saves
                .iter()
                .any(|save| save.slot.index() == ordinal)
            {
                Some(SavedValue::from_value(input.value(), origin))
            } else if training.demand.contains(&ordinal) {
                Some(SavedValue::from_layout(
                    input.layout().clone(),
                    origin,
                    input.dtype().identity(),
                ))
            } else {
                None
            }
        })
        .collect();

    crate::gradtrack::record_composite(
        (
            &RULE,
            SavedAttributes::Shared(Arc::clone(source) as Arc<dyn std::any::Any + Send + Sync>),
        ),
        inputs,
        (saved, outputs, &training.demand),
    );
}

fn backward(
    attributes: &dyn std::any::Any,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let source = attributes
        .downcast_ref::<Fusion>()
        .expect("training source");
    let training = source.training.as_ref().expect("derivative schedule");

    debug_assert!(
        request
            .demand()
            .ordinals()
            .eq(training.demand.iter().copied())
    );

    let mut pending: Vec<Option<Tensor>> = (0..training.specs.len()).map(|_| None).collect();
    pending[training.root] = Some(request.cotangents()[0].detach());
    let mut deferred = crate::gradtrack::deferred::DeferredWork::default();

    for step in &training.steps {
        let node = &source.nodes[step.node];
        let gy = pending[node.outputs[0].index()]
            .take()
            .expect("scheduled cotangent");

        if gy.numel() == 0 {
            deferred.flush()?;
            gy.eval()?;
        }

        let saved: Consist<_> = step
            .saves
            .iter()
            .map(|&(origin, slot, kind)| {
                if kind == SaveKind::Tensor {
                    request
                        .saved(SavedOrigin::input(slot))
                        .expect("captured input")
                        .snapshot(origin)
                } else {
                    let spec = &training.specs[slot];
                    SavedValue::from_layout(spec.layout.clone(), origin, spec.dtype)
                }
            })
            .collect();

        let parts = if let Some(vjp) = step.rule.requested_vjp {
            crate::gradtrack::requested::bind_demand(
                (vjp, node.operation.attributes()),
                RequestedInputs::from_ordinals(&step.demand),
                (saved.as_ref(), std::slice::from_ref(&gy)),
            )?
        } else {
            let full = (step.rule.vjp)(
                node.operation.attributes(),
                saved.as_ref(),
                std::slice::from_ref(&gy),
            )?;
            step.demand
                .iter()
                .map(|&ordinal| full[ordinal].clone())
                .collect()
        };

        for (&ordinal, part) in step.demand.iter().zip(parts) {
            let slot = node.inputs[ordinal].index();
            let combined = match pending[slot].take() {
                Some(existing) => crate::gradtrack::deferred_sum(&existing, &part)?,
                None => part,
            };

            deferred.admit(&combined)?;
            pending[slot] = Some(combined);
        }
    }

    training
        .demand
        .iter()
        .map(|&input_ordinal| {
            let gradient = pending[input_ordinal]
                .take()
                .expect("requested input contribution");
            Ok(InputGradient {
                input_ordinal,
                gradient: region(gradient)?,
            })
        })
        .collect()
}

fn legacy(
    attributes: &dyn std::any::Any,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let source = attributes
        .downcast_ref::<Fusion>()
        .expect("training source");
    let training = source.training.as_ref().expect("derivative schedule");

    backward(
        attributes,
        RequestedVjp::new(
            RequestedInputs::from_ordinals(&training.demand),
            saved,
            cotangents,
        ),
    )
    .map(|gradients| gradients.into_iter().map(|input| input.gradient).collect())
}

/// Reuses the ordinary planner for each pure deferred derivative region.
fn region(gradient: Tensor) -> Result<Tensor, TensorError> {
    let Some((artifact, inputs)) = crate::plan::make_up(gradient.value()) else {
        return Ok(gradient);
    };

    let operands: Consist<_> = inputs.into_iter().map(Tensor::from_value).collect();
    let references: Consist<_> = operands.as_ref().iter().collect();
    let mut outputs = artifact.run(gradient.value().runtime(), references.as_ref())?;

    Ok(outputs.remove(0))
}
