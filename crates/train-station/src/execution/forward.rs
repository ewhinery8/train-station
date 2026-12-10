//! Forward history admission; backward saves have their own lifetime and budget.

use std::collections::HashSet;
use std::rc::Rc;

use crate::execution::value::{
    Destinations, ExecState, Execution, StorageState, Value, output_value,
};
use crate::runtime::{DeferralPolicy, Runtime};

#[inline]
fn exceeds(limits: DeferralPolicy, history: ForwardHistory) -> bool {
    limits.is_immediate()
        || history.invocations > limits.max_invocations()
        || history.bytes > limits.max_bytes()
}

/// Conservative subtree summary. Shared dependencies are recounted only at a limit.
/// This adds two words per execution, with no allocation on ordinary admissions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(super) struct ForwardHistory {
    pub(super) invocations: usize,
    pub(super) bytes: usize,
}

impl ForwardHistory {
    pub(super) fn from_inputs(inputs: &[Rc<Value>]) -> Self {
        let mut history = Self {
            invocations: 1,
            bytes: 0,
        };

        for input in inputs {
            let previous = if let Some(execution) = input.execution()
                && execution.state.get() == ExecState::OnSheet
            {
                execution.forward_history.get()
            } else {
                Self {
                    invocations: 0,
                    bytes: backing(input).map_or(0, |(_, bytes)| bytes),
                }
            };
            history.invocations = history.invocations.saturating_add(previous.invocations);
            history.bytes = history.bytes.saturating_add(previous.bytes);
        }

        history
    }
}

impl Execution {
    pub(crate) fn admit_forward(self: &Rc<Self>, runtime: &Runtime) {
        let forced = self.bound_forward(DeferralPolicy::for_runtime(runtime));
        let history = if self.state.get() == ExecState::OnSheet {
            self.forward_history.get()
        } else {
            ForwardHistory::default()
        };

        runtime.note_forward_admission((history.invocations, history.bytes), forced);
    }

    pub(crate) fn bound_forward(self: &Rc<Self>, limits: DeferralPolicy) -> bool {
        if self.state.get() != ExecState::OnSheet || !exceeds(limits, self.forward_history.get()) {
            return false;
        }

        // An immediate call needs no allocation or graph recount before realizing.
        if !limits.is_immediate() {
            let history = recount(self, limits);
            self.forward_history.set(history);
            if !exceeds(limits, history) {
                return false;
            }
        }

        let root = match &self.destinations {
            Destinations::One { value, .. } => output_value(value),
            Destinations::Many(slots) => slots.iter().find_map(|slot| output_value(&slot.value)),
        };

        if let Some(root) = root {
            // Bounded admission is not an observation. Immediate public boundaries
            // separately propagate this failure before returning to the caller.
            let _ = Value::eval(&root);
            return true;
        }

        false
    }

    fn forward_output_bytes(&self) -> usize {
        match &self.destinations {
            Destinations::One { value, .. } => output_value(value).map_or(0, |value| {
                value
                    .layout()
                    .numel()
                    .saturating_mul(value.layout().element_stride())
            }),
            Destinations::Many(slots) => slots.iter().fold(0usize, |bytes, slot| {
                bytes.saturating_add(
                    slot.spec
                        .layout
                        .numel()
                        .saturating_mul(slot.spec.layout.element_stride()),
                )
            }),
        }
    }
}

/// Visits each pending invocation and each retained backing once. Stop as soon
/// as either limit proves a cut necessary; repeated edges never multiply work.
fn recount(root: &Rc<Execution>, limits: DeferralPolicy) -> ForwardHistory {
    let mut history = ForwardHistory {
        invocations: 1,
        bytes: 0,
    };
    let mut seen = HashSet::new();
    seen.insert(Rc::as_ptr(root));
    let mut storage = HashSet::new();
    let mut pending = vec![Rc::clone(root)];

    while let Some(execution) = pending.pop() {
        history.bytes = history
            .bytes
            .saturating_add(execution.forward_output_bytes());

        if exceeds(limits, history) {
            break;
        }

        for input in execution.inputs.borrow().as_ref() {
            if let Some(previous) = input.execution()
                && previous.state.get() == ExecState::OnSheet
            {
                // Insert when scheduling, rather than pushing every repeated
                // edge of a wide-arity call onto the worklist.
                if seen.insert(Rc::as_ptr(previous)) {
                    history.invocations = history.invocations.saturating_add(1);
                    pending.push(Rc::clone(previous));
                }
            } else if let Some((pointer, bytes)) = backing(input)
                && storage.insert(pointer)
            {
                history.bytes = history.bytes.saturating_add(bytes);
            }

            if exceeds(limits, history) {
                return history;
            }
        }
    }

    history
}

fn backing(value: &Value) -> Option<(*const u8, usize)> {
    match &*value.storage.borrow() {
        StorageState::InTheClear(body) => Some(body.bytes()),
        StorageState::InTheBlock(pending) => {
            Some((pending.lease.as_ptr(), pending.lease.capacity()))
        }
        StorageState::Uninitialized(allocation) => {
            Some((allocation.as_ptr(), allocation.capacity()))
        }
        StorageState::OnSheet | StorageState::Initializing | StorageState::BadOrder(_) => None,
    }
}
