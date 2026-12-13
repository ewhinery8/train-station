//! Recording of operation, view and item nodes onto the reverse-mode graph.

use std::rc::Rc;

use crate::consist::Consist;
use crate::gradtrack::differentiation::DifferentiationVTable;
use crate::gradtrack::graph::{Coupler, TrackNode, TrackRef};
use crate::gradtrack::mode::is_highball;
use crate::gradtrack::requested;
use crate::gradtrack::saved::{SavedAttributes, SavedOrigin, SavedValue};
use crate::gradtrack::view_save::ViewSave;
use crate::tensor::Tensor;

pub(crate) fn record_operation(
    rule: (&'static DifferentiationVTable, SavedAttributes),
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
) {
    let (differentiation, attributes) = rule;
    let differentiable = |tensor: &Tensor| tensor.dtype().caps().is_differentiable();

    if !is_highball()
        || !inputs.iter().any(|tensor| tensor.track().is_some())
        || !outputs.iter().any(differentiable)
    {
        return;
    }

    let requested = differentiation.requested_save.is_some();
    let edges: Consist<Coupler> = inputs
        .iter()
        .enumerate()
        .filter_map(|(index, input)| {
            if !differentiation.edges.recorded_edge(index, requested) {
                return None;
            }
            input.track().map(|track| Coupler::from_ref(track, index))
        })
        .collect();

    if edges.is_empty() {
        return;
    }

    let saved = if let Some(save) = differentiation.requested_save {
        requested::collect_requested(
            (save, attributes.as_any()),
            edges.as_ref(),
            (inputs, outputs),
        )
    } else {
        collect_saves(differentiation, inputs, outputs)
    };

    let node = TrackNode::new(
        (edges, saved, inputs.len()),
        (differentiation, attributes),
        outputs,
    );

    for (ordinal, output) in outputs.iter_mut().enumerate() {
        if differentiable(output) {
            output.set_track(Some(TrackRef::Node {
                node: Rc::clone(&node),
                ordinal,
            }));
        }
    }
}

pub(crate) fn record_view(source: &Tensor, result: &mut Tensor, view: ViewSave) {
    record_single(
        source,
        result,
        SavedValue::from_view(view, SavedOrigin::input(0), source.dtype().identity()),
    );
}

/// Records `result` as a one-edge child of `source` with this one save.
pub(super) fn record_single(source: &Tensor, result: &mut Tensor, save: SavedValue) {
    if !is_highball() {
        return;
    }
    let Some(track) = source.track() else {
        return;
    };

    let saved = Consist::One([save.with_device(source.device().id())]);
    let node = TrackNode::new(
        (Consist::One([Coupler::from_ref(track, 0)]), saved, 1),
        (DifferentiationVTable::view(), SavedAttributes::Unit),
        std::slice::from_ref(result),
    );
    result.set_track(Some(TrackRef::Node { node, ordinal: 0 }));
}

fn collect_saves(
    differentiation: &'static DifferentiationVTable,
    inputs: &[&Tensor],
    outputs: &[Tensor],
) -> Consist<SavedValue> {
    inputs
        .iter()
        .enumerate()
        .filter_map(|(index, input)| {
            if differentiation.save.inputs.contains(index) {
                Some(SavedValue::from_value(
                    input.value(),
                    SavedOrigin::input(index),
                ))
            } else if differentiation.edges.contains(index) {
                Some(
                    SavedValue::from_layout(
                        input.layout().clone(),
                        SavedOrigin::input(index),
                        input.dtype().identity(),
                    )
                    .with_device(input.device().id()),
                )
            } else {
                None
            }
        })
        .chain(outputs.iter().enumerate().filter_map(|(index, output)| {
            if differentiation.save.outputs.contains(index) {
                Some(SavedValue::from_value(
                    output.value(),
                    SavedOrigin::output(index),
                ))
            } else {
                None
            }
        }))
        .collect()
}
