//! Execution realize, failure, and output attachment.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::{mem, ptr};

use crate::consist::Consist;
#[cfg(test)]
use crate::dtype::CatalogDtypeId;
use crate::error::{ErrorKind, TensorError};
use crate::execution::device::publish_pending;
use crate::execution::dispatch::execute_dispatch;
use crate::execution::lifecycle::enqueue_drop;
use crate::execution::planned;
use crate::execution::publish::{input_spec, snapshot_inputs, snapshot_outputs};
use crate::execution::shell::allocate_execution;
#[cfg(test)]
use crate::execution::value::output_value;
use crate::execution::value::{
    Destinations, ExecState, Execution, Inputs, REENTRANT_REALIZE, Recipe, StorageState,
    UnwindGuard, Value, commit_error, commit_lease,
};
use crate::kernel::{ConfigurationQuery, KernelSignature, select_kernel};
use crate::layout::Layout;
use crate::memory::StorageLease;
use crate::operation::{
    CatalogOpId, InvocationAttributes, Numerics, OperationDescriptor, OperationKey, TensorSpec,
};
use crate::plan::{Executable, Extension, Identity, InvocationIdentity, Plan};
use crate::runtime::Runtime;

/// Tag for attribute bytes that are the operation's own canonical key.
const ATTRIBUTE_KEY_TAG: u8 = 0xff;

impl Execution {
    /// Element count of the only operand, without cloning any recipe or handle.
    #[inline]
    pub(crate) fn sole_input_numel(&self) -> Option<usize> {
        match &*self.inputs.borrow() {
            Inputs::One([value]) => Some(value.layout().numel()),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn dispatched_operation(&self) -> Option<CatalogOpId> {
        let recipe = self.recipe.take();
        let operation = match &recipe {
            Some(Recipe::Dispatch { operation, .. }) => Some(*operation),
            _ => None,
        };
        self.recipe.set(recipe);
        operation
    }

    pub(crate) fn fusion_snapshot(
        &self,
    ) -> Option<(
        CatalogOpId,
        InvocationAttributes,
        Numerics,
        Consist<Rc<Value>>,
    )> {
        if self.state.get() != ExecState::OnSheet
            || !self.single_destination()
            || !matches!(&*self.inputs.borrow(), Inputs::One(_) | Inputs::Two(_))
        {
            return None;
        }

        let recipe = self.recipe.take();
        let snapshot = recipe.clone();
        self.recipe.set(recipe);

        match snapshot {
            Some(Recipe::Dispatch {
                operation,
                attributes,
                numerics,
            }) => Some((operation, attributes, numerics, snapshot_inputs(self))),
            _ => None,
        }
    }

    pub(super) fn planned_snapshot(&self) -> Option<(Arc<Executable>, Consist<Rc<Value>>)> {
        if self.state.get() != ExecState::OnSheet || !self.single_destination() {
            return None;
        }

        let recipe = self.recipe.take();
        let snapshot = match &recipe {
            Some(Recipe::Planned(executable)) if executable.plan().tiled.is_some() => {
                Some(Arc::clone(executable))
            }
            _ => None,
        };
        self.recipe.set(recipe);
        snapshot.map(|executable| (executable, snapshot_inputs(self)))
    }

    pub(crate) fn install_fusion(&self, executable: Arc<Executable>, inputs: Consist<Rc<Value>>) {
        self.recipe.set(Some(Recipe::Planned(executable)));
        enqueue_drop(self.inputs.replace(inputs));
    }

    pub(crate) fn realize(this: &Rc<Self>) -> Result<(), TensorError> {
        Self::realize_in(this, None)
    }

    pub(super) fn realize_in(this: &Rc<Self>, live: Option<&Rc<Value>>) -> Result<(), TensorError> {
        match this.state.get() {
            ExecState::InTheClear => Ok(()),
            ExecState::BadOrder => Err(this.cloned_failure()),
            ExecState::InTheBlock => Ok(()),
            ExecState::Working => {
                let error = TensorError::execution(REENTRANT_REALIZE);
                this.fail(error.clone());
                Err(error)
            }
            ExecState::OnSheet => this.run_deferred(live),
        }
    }

    #[inline]
    pub(super) fn single_destination(&self) -> bool {
        matches!(self.destinations, Destinations::One { .. })
    }

    /// Detaches a retiring unique value while retaining auxiliary output metadata.
    pub(super) fn clear_output(&self, pointer: *const Value) {
        let clear = |slot: &Cell<Option<std::rc::Weak<Value>>>| {
            let weak = slot.take();
            if weak.as_ref().is_some_and(|weak| weak.as_ptr() != pointer) {
                slot.set(weak);
            }
        };

        match &self.destinations {
            Destinations::One { value, .. } => clear(value),
            Destinations::Many(slots) => {
                for slot in slots {
                    clear(&slot.value);
                }
            }
        }
    }

    pub(super) fn neutralize(&mut self) {
        self.recipe.set(None);
        self.state.set(ExecState::OnSheet);
        *self.failure.get_mut() = None;

        match &mut self.destinations {
            Destinations::One { value, .. } => {
                value.take();
            }
            Destinations::Many(slots) => {
                for slot in slots {
                    slot.value.take();
                }
            }
        }

        let inputs = mem::replace(self.inputs.get_mut(), Inputs::Empty);
        enqueue_drop(inputs);
    }

    /// Whether this call was recorded for gradients at apply.
    #[inline]
    pub(crate) fn is_tracked(&self) -> bool {
        self.tracked.get()
    }

    /// Marks this call as recorded for gradients: tuning never replays it.
    #[inline]
    pub(crate) fn mark_tracked(&self) {
        self.tracked.set(true);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn state(&self) -> ExecState {
        self.state.get()
    }

    #[inline]
    pub(crate) fn output_count(&self) -> usize {
        match &self.destinations {
            Destinations::One { .. } => 1,
            Destinations::Many(slots) => slots.len(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn output_dtype(&self, ordinal: usize) -> Option<CatalogDtypeId> {
        match &self.destinations {
            Destinations::One { dtype, .. } if ordinal == 0 => Some(*dtype),
            Destinations::Many(slots) => slots.get(ordinal).map(|slot| slot.spec.dtype),
            _ => None,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn output_numel(&self, ordinal: usize) -> Option<usize> {
        match &self.destinations {
            Destinations::One { value, .. } if ordinal == 0 => {
                output_value(value).map(|live| live.layout().numel())
            }
            Destinations::Many(slots) => slots.get(ordinal).map(|slot| slot.spec.layout.numel()),
            _ => None,
        }
    }

    pub(super) fn new(inputs: Inputs, destinations: Destinations, recipe: Recipe) -> Rc<Self> {
        for value in inputs.as_ref() {
            value.ownership.add_use();
        }

        allocate_execution(inputs, destinations, recipe)
    }

    fn run_deferred(self: &Rc<Self>, live: Option<&Rc<Value>>) -> Result<(), TensorError> {
        let Some(recipe) = self.recipe.take() else {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "execution recipe is missing",
            ));
        };

        self.state.set(ExecState::Working);
        let guard = UnwindGuard {
            execution: Rc::clone(self),
            armed: Cell::new(true),
        };

        match self.execute(recipe, live) {
            Ok(()) => {
                guard.armed.set(false);
                Ok(())
            }
            Err(error) => {
                self.fail(error.clone());
                guard.armed.set(false);
                Err(error)
            }
        }
    }

    fn execute(&self, recipe: Recipe, live: Option<&Rc<Value>>) -> Result<(), TensorError> {
        match recipe {
            Recipe::PassThrough => {
                let input = snapshot_inputs(self);
                if let Some(pending) = input
                    .as_ref()
                    .first()
                    .and_then(|value| value.pending_state())
                {
                    for ordinal in 0..self.output_count() {
                        publish_pending(self, ordinal, pending.clone());
                    }
                    self.inputs.replace(Inputs::Empty);
                    self.state.set(ExecState::InTheBlock);
                    return Ok(());
                }

                let lease = self.first_ready_lease()?;
                self.commit_ready(&lease);
                self.inputs.replace(Inputs::Empty);
                self.state.set(ExecState::InTheClear);
                Ok(())
            }
            Recipe::Dispatch {
                operation,
                attributes,
                numerics,
            } => execute_dispatch(self, (operation, &attributes, numerics), (live, None)),
            Recipe::Planned(executable) => planned::execute(self, &executable, live),
        }
    }

    fn first_ready_lease(&self) -> Result<StorageLease, TensorError> {
        let inputs = self.inputs.borrow();
        let value = inputs
            .as_ref()
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Execution, "execution has no inputs"))?;

        let mut storage = value.storage.borrow_mut();
        match &mut *storage {
            StorageState::InTheClear(body) => Ok(body.share()),
            StorageState::BadOrder(error) => Err(error.clone()),
            _ => Err(TensorError::new(ErrorKind::Execution, "input is not ready")),
        }
    }

    fn commit_ready(&self, lease: &StorageLease) {
        match &self.destinations {
            Destinations::One { value, .. } => commit_lease(value, lease),
            Destinations::Many(slots) => {
                for slot in slots.iter() {
                    commit_lease(&slot.value, lease);
                }
            }
        }
    }

    pub(super) fn fail(&self, error: TensorError) {
        self.state.set(ExecState::BadOrder);
        self.recipe.set(None);
        *self.failure.borrow_mut() = Some(error.clone());
        self.commit_failure(&error);
        self.inputs.replace(Inputs::Empty);
    }

    fn commit_failure(&self, error: &TensorError) {
        match &self.destinations {
            Destinations::One { value, .. } => commit_error(value, error),
            Destinations::Many(slots) => {
                for slot in slots.iter() {
                    commit_error(&slot.value, error);
                }
            }
        }
    }

    pub(super) fn cloned_failure(&self) -> TensorError {
        self.failure
            .borrow()
            .clone()
            .unwrap_or_else(|| TensorError::new(ErrorKind::Execution, "execution failed"))
    }

    pub(super) fn set_output(&self, ordinal: usize, value: &Rc<Value>) {
        let mut history = self.forward_history.get();
        history.bytes = history.bytes.saturating_add(
            value
                .layout()
                .numel()
                .saturating_mul(value.layout().element_stride()),
        );
        self.forward_history.set(history);

        let slot = match &self.destinations {
            Destinations::One { value, .. } => value,
            Destinations::Many(slots) => &slots[ordinal].value,
        };

        assert!(
            slot.replace(Some(Rc::downgrade(value))).is_none(),
            "output attached once"
        );
    }
}

impl Runtime {
    pub(crate) fn executable_for(
        &self,
        execution: &Execution,
    ) -> Result<Arc<Executable>, TensorError> {
        self.capture_executable(execution, true)
    }

    pub(crate) fn capture_executable(
        &self,
        execution: &Execution,
        retain: bool,
    ) -> Result<Arc<Executable>, TensorError> {
        let recipe = execution.recipe.take();
        let snapshot = recipe.clone();
        execution.recipe.set(recipe);

        if let Some(Recipe::Planned(executable)) = snapshot {
            return Ok(executable);
        }

        let Some(Recipe::Dispatch {
            operation,
            attributes,
            numerics,
        }) = snapshot
        else {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "executable requires a deferred kernel operation",
            ));
        };

        let descriptor = self
            .catalog()
            .operation(operation)
            .expect("validated operation");
        let key = reusable_key(descriptor, &attributes)?;
        let inputs = snapshot_inputs(execution);
        let outputs = snapshot_outputs(execution);
        let input_specs: Consist<_> = inputs
            .as_ref()
            .iter()
            .map(|value| input_spec(value))
            .collect();
        let output_specs: Consist<_> = outputs
            .as_ref()
            .iter()
            .map(|output| output.spec(self))
            .collect();

        let encode = |identity: &mut Identity<'_>| {
            identity.word(0);
            identity.invocation(&InvocationIdentity {
                operation: descriptor.identity(),
                attributes: (ATTRIBUTE_KEY_TAG, key.as_bytes()),
                numerics,
                inputs: input_specs.as_ref(),
                outputs: output_specs.as_ref(),
            });
        };

        if retain && let Some(artifact) = self.cached_plan(&encode) {
            return Ok(artifact);
        }

        let artifact = self.executable_from(Captured {
            operation,
            attributes,
            numerics,
            descriptor,
            inputs: input_specs.as_ref(),
            outputs: output_specs.as_ref(),
        })?;

        if retain {
            self.cache_plan(&encode, &artifact);
        }

        Ok(artifact)
    }
}

/// A reusable dispatch recipe with the operand specs it was captured for.
struct Captured<'a> {
    operation: CatalogOpId,
    attributes: InvocationAttributes,
    numerics: Numerics,
    descriptor: &'a OperationDescriptor,
    inputs: &'a [TensorSpec<&'a Layout>],
    outputs: &'a [TensorSpec<&'a Layout>],
}

/// The semantic key of a pure, keyed operation; any other operation has no reusable snapshot.
fn reusable_key(
    descriptor: &OperationDescriptor,
    attributes: &InvocationAttributes,
) -> Result<OperationKey, TensorError> {
    match descriptor.key(attributes.as_any())? {
        Some(key) if descriptor.effects().is_pure() => Ok(key),
        _ => Err(TensorError::new(
            ErrorKind::Catalog,
            "operation has no reusable semantic snapshot",
        )),
    }
}

impl Runtime {
    /// Selects the kernel for a captured recipe and freezes it as an executable.
    fn executable_from(&self, captured: Captured<'_>) -> Result<Arc<Executable>, TensorError> {
        let Captured {
            operation,
            attributes,
            numerics,
            descriptor,
            inputs,
            outputs,
        } = captured;

        let hardware = self.cpu_hardware();
        let worker_limit = self
            .cpu_executor()
            .client_worker_limit(self.cpu_client())
            .max(1) as u32;

        let query = ConfigurationQuery::new(
            KernelSignature {
                inputs,
                outputs,
                numerics,
            },
            Some(&hardware),
            worker_limit,
        );

        let selected = select_kernel(self.catalog(), (operation, attributes.as_any()), query)?;
        let kernel_index = self
            .catalog()
            .kernels()
            .iter()
            .position(|kernel| ptr::eq(kernel, selected.kernel))
            .expect("catalog owns kernel");

        let owned = |spec: &TensorSpec<&Layout>| {
            TensorSpec::new(spec.dtype, spec.layout.clone(), spec.device)
        };

        Ok(Arc::new(Executable {
            plan: Plan {
                source: None,
                tiled: None,
                physical: None,
                scratch: Box::new([]),
                operation,
                attributes,
                inputs: inputs.iter().map(owned).collect(),
                outputs: outputs.iter().map(owned).collect(),
                numerics,
                failure: descriptor.failure(),
                aliases: descriptor.aliases().into(),
                kernel: selected.kernel.identity(),
                kernel_index,
                configuration: selected.configuration,
                hardware_epoch: hardware.epoch(),
                worker_limit,
                cost: selected.cost,
                fallback: selected.fallback,
                extension: Extension::None,
            },
            catalog: Arc::clone(self.catalog()),
        }))
    }
}
