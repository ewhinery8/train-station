//! Iterative realization, failure propagation, and graph teardown.
use std::rc::Rc;
use std::{mem, thread};

use crate::error::{ErrorKind, TensorError};
use crate::execution::tiled;
use crate::execution::value::{ExecState, Execution, Inputs, StorageState, Value};
use crate::plan::automatic;

/// One frame on a realize/drop worklist. Hop: one stop on the drag.
enum Hop {
    Value(Rc<Value>),
    Run(Rc<Execution>),
}

/// Iterative realize/drop worklist. Drag: cars being switched as one movement.
struct Drag(Vec<Hop>);
impl Drop for Drag {
    fn drop(&mut self) {
        if thread::panicking() {
            for frame in &self.0 {
                if let Hop::Run(execution) = frame {
                    execution.fail(TensorError::new(
                        ErrorKind::Execution,
                        "dependency realization panicked",
                    ));
                }
            }
        }
    }
}

pub(crate) fn realize_invocation(execution: &Rc<Execution>) -> Result<(), TensorError> {
    // Only a fully ready input set skips the worklist. A BadOrder input must
    // fall through so Drag still fails this consumer, matching the iterative path.
    if matches!(inputs_ready(execution), Ok(true)) {
        return Execution::realize(execution);
    }

    let mut work = Vec::with_capacity(1 + input_count(execution));
    work.push(Hop::Run(Rc::clone(execution)));
    push_inputs(execution, &mut work);
    run_work(work)
}

pub(super) fn realize_pending(root: &Rc<Value>) -> Result<(), TensorError> {
    submit_pending(root)?;
    root.finish_pending()
}

pub(super) fn submit_pending(root: &Rc<Value>) -> Result<(), TensorError> {
    let initialize = match &*root.storage.borrow() {
        StorageState::InTheClear(_) | StorageState::InTheBlock(_) => return Ok(()),
        StorageState::BadOrder(error) => return Err(error.clone()),
        StorageState::OnSheet => false,
        StorageState::Uninitialized(_) | StorageState::Initializing => true,
    };

    if initialize {
        return root.initialize_uninitialized();
    }

    if let Some(execution) = root.execution.as_ref()
        && matches!(inputs_ready(execution), Ok(true))
    {
        return Execution::realize_in(execution, Some(root));
    }

    run_work(vec![Hop::Value(Rc::clone(root))])
}

fn inputs_ready(execution: &Execution) -> Result<bool, TensorError> {
    for value in execution.inputs.borrow().as_ref() {
        if !value_ready(value)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn value_ready(value: &Value) -> Result<bool, TensorError> {
    match &*value.storage.borrow() {
        StorageState::InTheClear(_) => Ok(true),
        StorageState::BadOrder(error) => Err(error.clone()),
        StorageState::OnSheet
        | StorageState::Uninitialized(_)
        | StorageState::Initializing
        | StorageState::InTheBlock(_) => Ok(false),
    }
}

fn input_count(execution: &Execution) -> usize {
    execution.inputs.borrow().len()
}

fn run_work(frames: Vec<Hop>) -> Result<(), TensorError> {
    let mut stack = Drag(frames);
    while !stack.0.is_empty() {
        let count = stack.0.len();

        if count >= 2
            && let (Hop::Value(first), Hop::Value(second)) =
                (&stack.0[count - 1], &stack.0[count - 2])
        {
            match tiled::batch::batch(first, second) {
                Ok(true) => {
                    stack.0.pop();
                    stack.0.pop();
                    continue;
                }
                Ok(false) => {}
                Err(error) => {
                    for pending in &stack.0 {
                        if let Hop::Run(execution) = pending {
                            execution.fail(error.clone());
                        }
                    }
                    return Err(error);
                }
            }
        }

        let frame = stack.0.pop().expect("nonempty realization worklist");
        let result = match frame {
            Hop::Value(value) => schedule_value(value, &mut stack.0),
            Hop::Run(execution) => Execution::realize(&execution),
        };

        if let Err(error) = result {
            // Run frames are consumers waiting on the failed dependency.
            // Pending sibling Value frames are independent and remain untouched.
            for pending in &stack.0 {
                if let Hop::Run(execution) = pending {
                    execution.fail(error.clone());
                }
            }
            return Err(error);
        }
    }

    Ok(())
}

fn schedule_value(value: Rc<Value>, stack: &mut Vec<Hop>) -> Result<(), TensorError> {
    let initialize = match &*value.storage.borrow() {
        StorageState::InTheClear(_) | StorageState::InTheBlock(_) => return Ok(()),
        StorageState::BadOrder(error) => return Err(error.clone()),
        StorageState::OnSheet => false,
        StorageState::Uninitialized(_) | StorageState::Initializing => true,
    };

    if initialize {
        return value.initialize_uninitialized();
    }

    let Some(execution) = value.execution.as_ref() else {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "deferred value has no execution",
        ));
    };

    match execution.state.get() {
        ExecState::InTheClear => Ok(()),
        ExecState::BadOrder => Err(execution.cloned_failure()),
        ExecState::Working | ExecState::InTheBlock => Execution::realize(execution),
        ExecState::OnSheet => {
            if let Some((executable, inputs)) = automatic(&value) {
                execution.install_fusion(executable, inputs);
            }

            if execution.state.get() != ExecState::OnSheet {
                return Execution::realize(execution);
            }

            stack.push(Hop::Run(Rc::clone(execution)));
            push_inputs(execution, stack);
            Ok(())
        }
    }
}

fn push_inputs(execution: &Execution, stack: &mut Vec<Hop>) {
    stack.extend(
        execution
            .inputs
            .borrow()
            .as_ref()
            .iter()
            .map(|value| Hop::Value(Rc::clone(value))),
    );
}

pub(super) fn enqueue_drop(values: Inputs) {
    let mut pending: Vec<Rc<Value>> = values.into_iter().collect();

    while let Some(value) = pending.pop() {
        if let Ok(mut value) = Rc::try_unwrap(value)
            && let Some(execution) = value.execution.take()
            && let Ok(mut execution) = Rc::try_unwrap(execution)
        {
            execution.recipe.set(None);
            pending.extend(mem::replace(execution.inputs.get_mut(), Inputs::Empty));
        }
    }
}

pub(super) fn drain_execution(execution: Rc<Execution>) {
    if let Ok(mut execution) = Rc::try_unwrap(execution) {
        execution.recipe.set(None);
        enqueue_drop(mem::replace(execution.inputs.get_mut(), Inputs::Empty));
    }
}
