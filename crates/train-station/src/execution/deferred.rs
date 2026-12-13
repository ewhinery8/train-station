//! Deferred executions and the on-sheet output values attached to them.
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::dtype::CatalogDtypeId;
use crate::execution::ownership::Ownership;
use crate::execution::shell::{allocate_output, allocate_value, take_output_slots};
use crate::execution::value::{
    DeferredOutput, Destinations, Execution, OutputSlot, Recipe, StorageState, Value,
};
use crate::layout::Layout;
use crate::operation::{CatalogOpId, InvocationAttributes, Numerics};
use crate::plan::Executable;
use crate::runtime::{DeviceInstance, Runtime};
use crate::tensor::Tensor;

pub(crate) fn bind_executable(
    executable: &Arc<Executable>,
    runtime: &Runtime,
    inputs: &[&Tensor],
) -> Consist<Rc<Value>> {
    let outputs = executable
        .plan()
        .outputs()
        .iter()
        .map(|spec| DeferredOutput {
            dtype: runtime
                .catalog()
                .lookup_dtype(spec.dtype)
                .expect("validated dtype"),
            layout: spec.layout.clone(),
            device: *runtime
                .catalog()
                .lookup_device(spec.device)
                .expect("validated device"),
        })
        .collect();

    bind_executable_with(executable, (runtime, inputs), (outputs, 0))
}

/// Binds an executable whose outputs were resolved by the caller (a guarded variant
/// resolves its contiguous layouts from runtime extents before any handle escapes).
/// `ordinal` selects the schedule of a generated device variant (0 is its default).
pub(crate) fn bind_executable_with(
    executable: &Arc<Executable>,
    (runtime, inputs): (&Runtime, &[&Tensor]),
    (outputs, ordinal): (Consist<DeferredOutput>, u8),
) -> Consist<Rc<Value>> {
    let (execution, values) = deferred_recipe(
        (
            runtime,
            inputs
                .iter()
                .map(|input| Rc::clone(input.value()))
                .collect(),
        ),
        outputs,
        Recipe::Planned(Arc::clone(executable)),
    );
    execution.ordinal.set(ordinal);
    execution.admit_forward(runtime);

    values
}

pub(super) fn deferred_dispatch(
    bound: (&Runtime, Consist<Rc<Value>>),
    outputs: Consist<DeferredOutput>,
    invocation: (CatalogOpId, InvocationAttributes, Numerics),
) -> (Rc<Execution>, Consist<Rc<Value>>) {
    deferred_recipe(
        bound,
        outputs,
        Recipe::Dispatch {
            operation: invocation.0,
            attributes: invocation.1,
            numerics: invocation.2,
        },
    )
}

/// One-output [`deferred_dispatch`]: the inferred layout is copied once, into its heap
/// value, instead of through an output list.
pub(super) fn deferred_single(
    bound: (&Runtime, Consist<Rc<Value>>),
    output: (CatalogDtypeId, &Layout, DeviceInstance),
    invocation: (CatalogOpId, InvocationAttributes, Numerics),
) -> (Rc<Execution>, Rc<Value>) {
    let (runtime, inputs) = bound;
    let (dtype, layout, device) = output;
    let destinations = Destinations::One {
        value: Cell::new(None),
        #[cfg(test)]
        dtype,
    };
    let recipe = Recipe::Dispatch {
        operation: invocation.0,
        attributes: invocation.1,
        numerics: invocation.2,
    };

    let execution = Execution::new(inputs, destinations, recipe);
    let value = allocate_output((runtime, &execution), (dtype, layout, device.id()));
    execution.set_output(0, &value);

    (execution, value)
}

fn deferred_recipe(
    bound: (&Runtime, Consist<Rc<Value>>),
    outputs: Consist<DeferredOutput>,
    recipe: Recipe,
) -> (Rc<Execution>, Consist<Rc<Value>>) {
    let (runtime, inputs) = bound;

    let destinations = match outputs.as_ref() {
        [_] => Destinations::One {
            value: Cell::new(None),
            #[cfg(test)]
            dtype: outputs.as_ref()[0].dtype,
        },
        _ => {
            let slots = if let Some(mut slots) = take_output_slots(outputs.len()) {
                for (slot, output) in slots.iter_mut().zip(outputs.as_ref()) {
                    slot.spec = DeferredOutput {
                        dtype: output.dtype,
                        layout: output.layout.clone(),
                        device: output.device,
                    };
                }
                slots
            } else {
                outputs
                    .as_ref()
                    .iter()
                    .map(|output| OutputSlot {
                        value: Cell::new(None),
                        spec: DeferredOutput {
                            dtype: output.dtype,
                            layout: output.layout.clone(),
                            device: output.device,
                        },
                    })
                    .collect()
            };

            Destinations::Many(slots)
        }
    };

    let execution = Execution::new(inputs, destinations, recipe);
    let values = outputs
        .into_iter()
        .enumerate()
        .map(|output| deferred_value(runtime, &execution, output))
        .collect();

    (execution, values)
}

/// The on-sheet value of output `ordinal`, attached to its execution.
#[inline]
fn deferred_value(
    runtime: &Runtime,
    execution: &Rc<Execution>,
    (ordinal, output): (usize, DeferredOutput),
) -> Rc<Value> {
    let value = allocate_value(Value {
        ownership: Ownership::new(),
        runtime: Some(Runtime::clone(runtime)),
        dtype: output.dtype,
        layout: output.layout,
        device: output.device.id(),
        storage: RefCell::new(StorageState::OnSheet),
        execution: Some(Rc::clone(execution)),
        #[cfg(test)]
        output_ordinal: ordinal,
    });

    execution.set_output(ordinal, &value);
    value
}
