//! Owner-local immutable values and deferred executions.
//!
//! `Value`/`Execution` stay crate-private. Layout lives in the heap `Value`.
//! Realize and drop walk the DAG iteratively.

use std::cell::{Cell, RefCell};
use std::mem::{self, size_of};
use std::rc::{Rc, Weak};
use std::sync::Arc;

use crate::consist::Consist;
use crate::dtype::CatalogDtypeId;
use crate::error::{ErrorKind, TensorError};
use crate::execution::deferred::{deferred_dispatch, deferred_single};
use crate::execution::device::InTheBlock;
use crate::execution::forward::ForwardHistory;
use crate::execution::lifecycle::{drain_execution, enqueue_drop, realize_pending};
use crate::execution::ownership::Ownership;
use crate::execution::shell::allocate_value;
use crate::layout::Layout;
use crate::memory::{Allocation, StorageBody, StorageLease};
use crate::operation::{CatalogOpId, InvocationAttributes, Numerics};
use crate::plan::Executable;
use crate::runtime::{CatalogDeviceId, DeviceInstance, Runtime};

const _: () = assert!(size_of::<Option<Runtime>>() == size_of::<Runtime>());

/// Heap identity: dtype, layout, device, and owner-local storage/execution state.
pub(crate) struct Value {
    pub(super) ownership: Ownership,
    /// `None` only in a parked shell, after storage was returned. Live values
    /// always hold an owner. `Runtime` is an `Rc`, so `Option` does not add a word.
    pub(super) runtime: Option<Runtime>,
    pub(super) dtype: CatalogDtypeId,
    pub(super) layout: Layout,
    pub(super) device: CatalogDeviceId,
    pub(super) storage: RefCell<StorageState>,
    pub(super) execution: Option<Rc<Execution>>,
    #[cfg(test)]
    pub(super) output_ordinal: usize,
}

/// Pending, completed, or failed storage for one [`Value`].
pub(crate) enum StorageState {
    /// Deferred storage. OnSheet: on the train sheet, not yet realized.
    OnSheet,
    /// Allocated backing whose element representations are not initialized.
    Uninitialized(Allocation),
    /// Initialization is running; reentrant observation poisons publication.
    Initializing,
    /// Async pending; occupying the device until last-access completion.
    InTheBlock(Box<InTheBlock>),
    /// Ready storage; the body is published. InTheClear: through the block, outputs published.
    InTheClear(StorageBody),
    /// Failed storage; do not haul.
    BadOrder(TensorError),
}

/// One invocation: strong inputs, weak outputs, owner-local state.
pub(crate) struct Execution {
    pub(super) forward_history: Cell<ForwardHistory>,
    pub(super) inputs: RefCell<Inputs>,
    pub(super) destinations: Destinations,
    pub(super) state: Cell<ExecState>,
    pub(super) failure: RefCell<Option<TensorError>>,
    pub(super) recipe: Cell<Option<Recipe>>,
    /// Set at apply when this call was recorded for gradients. Tuning never replays it.
    pub(super) tracked: Cell<bool>,
    /// Schedule of a generated device variant, an index into its entry's configurations.
    pub(super) ordinal: Cell<u8>,
}

/// Invocation lifecycle. Small identifier; traits land with the type.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ExecState {
    /// Deferred execution. OnSheet: on the train sheet, not yet called.
    OnSheet,
    /// Realization in progress. Working: the movement is occupying the block.
    Working,
    /// Async pending; occupying the device until last access completes.
    InTheBlock,
    /// Ready; outputs published. InTheClear: through the block, outputs published.
    InTheClear,
    /// Failed; do not haul. BadOrder: set out, do not haul.
    BadOrder,
}

/// Parts for a completed value. Getters on the resulting [`Value`] are infallible.
pub(crate) struct ReadyValue {
    pub runtime: Runtime,
    pub dtype: CatalogDtypeId,
    pub layout: Layout,
    pub device: DeviceInstance,
    pub lease: StorageLease,
}

/// Inferred output metadata captured at apply.
pub(crate) struct DeferredOutput {
    pub dtype: CatalogDtypeId,
    pub layout: Layout,
    pub device: DeviceInstance,
}

#[derive(Clone)]
pub(super) enum Recipe {
    PassThrough,
    Dispatch {
        operation: CatalogOpId,
        attributes: InvocationAttributes,
        numerics: Numerics,
    },
    Planned(Arc<Executable>),
}

pub(super) type Inputs = Consist<Rc<Value>>;

pub(super) struct OutputSlot {
    pub(super) value: Cell<Option<Weak<Value>>>,
    pub(super) spec: DeferredOutput,
}

pub(super) enum Destinations {
    One {
        value: Cell<Option<Weak<Value>>>,
        #[cfg(test)]
        dtype: CatalogDtypeId,
    },
    Many(Box<[OutputSlot]>),
}

pub(super) struct UnwindGuard {
    pub(super) execution: Rc<Execution>,
    pub(super) armed: Cell<bool>,
}

impl Value {
    #[inline]
    pub(crate) fn add_handle(&self) {
        self.ownership.add_handle();
    }

    #[inline]
    pub(crate) fn remove_handle(&self) {
        self.ownership.remove_handle();
    }

    #[inline]
    pub(crate) fn pin_save(&self) {
        self.ownership.pin();
    }

    #[inline]
    pub(crate) fn fusion_pending(&self) -> bool {
        matches!(*self.storage.borrow(), StorageState::OnSheet)
            && self
                .execution
                .as_ref()
                .is_some_and(|execution| execution.state.get() == ExecState::OnSheet)
    }

    #[inline]
    pub(crate) const fn fusion_private(&self) -> bool {
        self.ownership.is_private()
    }

    #[inline]
    pub(crate) const fn execution(&self) -> Option<&Rc<Execution>> {
        self.execution.as_ref()
    }

    pub(crate) fn ready(parts: ReadyValue) -> Rc<Self> {
        allocate_value(Self {
            ownership: Ownership::new(),
            runtime: Some(parts.runtime),
            dtype: parts.dtype,
            layout: parts.layout,
            device: parts.device.id(),
            storage: RefCell::new(StorageState::InTheClear(StorageBody::Shared(parts.lease))),
            execution: None,
            #[cfg(test)]
            output_ordinal: 0,
        })
    }

    /// Allocated backing stays outside initialized publication until consumed.
    pub(crate) fn uninitialized(
        runtime: Runtime,
        output: DeferredOutput,
        allocation: Allocation,
    ) -> Rc<Self> {
        allocate_value(Self {
            ownership: Ownership::new(),
            runtime: Some(runtime),
            dtype: output.dtype,
            layout: output.layout,
            device: output.device.id(),
            storage: RefCell::new(StorageState::Uninitialized(allocation)),
            execution: None,
            #[cfg(test)]
            output_ordinal: 0,
        })
    }

    #[inline]
    pub(crate) fn is_uninitialized(&self) -> bool {
        matches!(*self.storage.borrow(), StorageState::Uninitialized(_))
    }

    /// Visits dependencies only for replay-safe pure numeric work.
    pub(crate) fn defer_inputs(&self, pending: &mut Vec<Rc<Value>>, limit: usize) -> bool {
        let Some(execution) = &self.execution else {
            return true;
        };

        let pure = match execution.recipe.take() {
            Some(recipe) => {
                let pure = match &recipe {
                    Recipe::PassThrough => true,
                    Recipe::Dispatch { operation, .. } => {
                        let descriptor = self
                            .runtime()
                            .catalog()
                            .operation(*operation)
                            .expect("bound operation");
                        descriptor.effects().is_pure()
                            && !descriptor.failure().is_content_fallible()
                    }
                    Recipe::Planned(plan) => !plan.plan().failure().is_content_fallible(),
                };
                execution.recipe.set(Some(recipe));
                pure
            }
            None => false,
        };

        if pure {
            let inputs = execution.inputs.borrow();
            if inputs.len() > limit {
                return false;
            }
            pending.extend(inputs.as_ref().iter().map(Rc::clone));
        }

        pure
    }

    pub(crate) fn deferred_dispatch(
        bound: (&Runtime, Consist<Rc<Self>>),
        outputs: Consist<DeferredOutput>,
        invocation: (CatalogOpId, InvocationAttributes, Numerics),
    ) -> (Rc<Execution>, Consist<Rc<Self>>) {
        deferred_dispatch(bound, outputs, invocation)
    }

    /// One-output [`Self::deferred_dispatch`] with no output list on either side.
    #[inline]
    pub(crate) fn deferred_single(
        bound: (&Runtime, Consist<Rc<Self>>),
        output: (CatalogDtypeId, &Layout, DeviceInstance),
        invocation: (CatalogOpId, InvocationAttributes, Numerics),
    ) -> (Rc<Execution>, Rc<Self>) {
        deferred_single(bound, output, invocation)
    }

    pub(crate) fn realize(this: &Rc<Self>) -> Result<StorageLease, TensorError> {
        if let Some(lease) = this.ready_lease() {
            return Ok(lease);
        }

        realize_pending(this)?;
        this.finish_pending()?;
        this.finished_lease()
    }

    /// Complete the value without acquiring a storage lease for the observer.
    #[inline]
    pub(crate) fn eval(this: &Rc<Self>) -> Result<(), TensorError> {
        realize_pending(this)
    }

    /// Uniqueness proof for published storage. Uses `Rc::get_mut` and `Arc::get_mut`.
    pub(crate) fn exclusive_allocation(this: &mut Rc<Self>) -> Option<&mut Allocation> {
        let value = Rc::get_mut(this)?;
        match value.storage.get_mut() {
            StorageState::InTheClear(body) => body.allocation_mut(),
            StorageState::OnSheet
            | StorageState::Uninitialized(_)
            | StorageState::Initializing
            | StorageState::InTheBlock(_)
            | StorageState::BadOrder(_) => None,
        }
    }

    /// Replaces ready storage on a uniquely owned value.
    pub(crate) fn install_exclusive_lease(
        this: &mut Rc<Self>,
        lease: StorageLease,
    ) -> Result<(), StorageLease> {
        let Some(value) = Rc::get_mut(this) else {
            return Err(lease);
        };

        value.release_unique_storage();
        *value.storage.get_mut() = StorageState::InTheClear(match lease.try_unwrap() {
            Ok(allocation) => StorageBody::Unique(allocation),
            Err(lease) => StorageBody::Shared(lease),
        });

        Ok(())
    }

    #[inline]
    pub(crate) fn runtime(&self) -> &Runtime {
        // SAFETY: constructors store `Some`. Parking clears the owner only after
        // the value is unpublished, and nothing reads a parked shell.
        unsafe { self.runtime.as_ref().unwrap_unchecked() }
    }

    #[inline]
    pub(super) fn detach_runtime(&mut self) {
        self.runtime = None;
    }

    #[inline]
    pub(crate) const fn dtype(&self) -> CatalogDtypeId {
        self.dtype
    }

    #[inline]
    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    #[inline]
    pub(crate) fn device(&self) -> &DeviceInstance {
        &self.runtime().catalog().devices()[self.device.index() as usize]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn output_ordinal(&self) -> usize {
        self.output_ordinal
    }

    #[inline]
    pub(crate) fn is_ready(&self) -> bool {
        matches!(*self.storage.borrow(), StorageState::InTheClear(_))
    }

    /// Whether this value's own initialization or execution is running, so observing it now
    /// would reenter its realization (which poisons the value).
    pub(crate) fn is_realizing(&self) -> bool {
        let is_initializing = self.storage.try_borrow().map_or(true, |storage| {
            matches!(*storage, StorageState::Initializing)
        });

        is_initializing
            || self
                .execution
                .as_ref()
                .is_some_and(|execution| execution.state.get() == ExecState::Working)
    }

    pub(super) fn ready_lease(&self) -> Option<StorageLease> {
        let mut storage = self.storage.borrow_mut();
        match &mut *storage {
            StorageState::InTheClear(body) => Some(body.share()),
            StorageState::OnSheet
            | StorageState::Uninitialized(_)
            | StorageState::Initializing
            | StorageState::InTheBlock(_)
            | StorageState::BadOrder(_) => None,
        }
    }

    pub(super) fn install_state(&self, next: StorageState) {
        let previous = mem::replace(&mut *self.storage.borrow_mut(), next);
        drop(previous);
    }

    pub(super) fn release_unique_storage(&mut self) {
        let storage = mem::replace(self.storage.get_mut(), StorageState::OnSheet);
        drop(storage);
    }

    fn finished_lease(&self) -> Result<StorageLease, TensorError> {
        let mut storage = self.storage.borrow_mut();
        match &mut *storage {
            StorageState::InTheClear(body) => Ok(body.share()),
            StorageState::BadOrder(error) => Err(error.clone()),
            StorageState::OnSheet
            | StorageState::Uninitialized(_)
            | StorageState::Initializing
            | StorageState::InTheBlock(_) => Err(TensorError::new(
                ErrorKind::Execution,
                "value is still deferred after realize",
            )),
        }
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        self.release_unique_storage();
        if let Some(execution) = self.execution.take() {
            drain_execution(execution);
        }
    }
}

impl Drop for Execution {
    fn drop(&mut self) {
        self.recipe.set(None);
        let inputs = self.inputs.replace(Inputs::Empty);
        enqueue_drop(inputs);
    }
}

impl Drop for UnwindGuard {
    fn drop(&mut self) {
        if self.armed.get() {
            self.execution.fail(TensorError::new(
                ErrorKind::Execution,
                "realization panicked",
            ));
        }
    }
}

#[inline]
pub(super) fn output_value(slot: &Cell<Option<Weak<Value>>>) -> Option<Rc<Value>> {
    let weak = slot.take();
    let value = weak.as_ref().and_then(Weak::upgrade);
    slot.set(weak);

    value
}

pub(super) fn commit_lease(value: &Cell<Option<Weak<Value>>>, lease: &StorageLease) {
    if let Some(value) = output_value(value) {
        value.install_state(StorageState::InTheClear(StorageBody::Shared(
            StorageLease::clone(lease),
        )));
    }
}

pub(super) fn commit_error(value: &Cell<Option<Weak<Value>>>, error: &TensorError) {
    if let Some(value) = output_value(value) {
        value.install_state(StorageState::BadOrder(error.clone()));
    }
}

pub(super) const REENTRANT_REALIZE: &str = "reentrant realize";
