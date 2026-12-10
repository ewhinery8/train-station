//! Current automatic replacements and complete-source execution fallback.
use std::rc::Rc;
use std::sync::Arc;

use crate::execution::publish::{Publication, snapshot_inputs};
use crate::execution::value::{ExecState, Execution, Inputs, Value};
use crate::execution::{dispatch, generated, generated_device, physical, structured, tiled};
use crate::plan::Extension;
use crate::{Executable, Fusion, TensorError};

pub(super) fn execute(
    execution: &Execution,
    executable: &Arc<Executable>,
    live: Option<&Rc<Value>>,
) -> Result<(), TensorError> {
    if executable.plan().physical.is_some()
        || executable.plan().tiled.is_some()
        || !matches!(executable.plan().extension, Extension::None)
    {
        for input in snapshot_inputs(execution) {
            input.finish_pending()?;
        }
    }

    if executable.plan().physical.is_some() {
        return physical::execute(execution, executable, live);
    }

    if let Some(source) = executable.plan().fusion() {
        let current = {
            let inputs = execution.inputs.borrow();
            let first = inputs
                .as_ref()
                .first()
                .expect("automatic region has external inputs");
            executable.is_current(first.runtime())
        };

        // Device code does not depend on the CPU hardware snapshot or worker limit.
        if !current && !matches!(executable.plan().extension, Extension::Device(_)) {
            return source_fallback(execution, (source, live));
        }
    }

    if matches!(executable.plan().extension, Extension::Structured(_)) {
        return structured::execute(execution, executable, live);
    }

    if matches!(executable.plan().extension, Extension::Native(_)) {
        generated::execute(execution, executable, live)
    } else if matches!(executable.plan().extension, Extension::Device(_)) {
        generated_device::execute(execution, executable, live)
    } else if executable.plan().tiled.is_some() {
        tiled::execute(execution, executable, live)
    } else {
        dispatch::execute_dispatch(
            execution,
            (
                executable.plan().operation(),
                &executable.plan().attributes,
                executable.plan().numerics(),
            ),
            (live, Some(executable)),
        )
    }
}

/// Runs the complete ordered source in place of an unusable compiled schedule,
/// before any storage or worker of that schedule was committed.
pub(super) fn source_fallback(
    execution: &Execution,
    (source, live): (&Fusion, Option<&Rc<Value>>),
) -> Result<(), TensorError> {
    let inputs = snapshot_inputs(execution);
    let runtime = inputs.as_ref()[0].runtime();

    physical::binding::fallback(
        runtime,
        (source, inputs.as_ref()),
        Publication { execution, live },
    )?;

    execution.inputs.replace(Inputs::Empty);
    execution.state.set(ExecState::InTheClear);
    Ok(())
}
