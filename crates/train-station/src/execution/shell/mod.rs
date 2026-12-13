//! Two parked `Value` boxes and one short-output `Execution` box per owner thread.
//!
//! A unique drop keeps the `Rc` allocation. The next construct of that kind
//! rewrites it. Further live objects allocate normally. Thread exit drops the shells.

use std::cell::{Cell, RefCell};
use std::mem;
use std::ptr::{self, NonNull};
use std::rc::Rc;

use crate::dtype::CatalogDtypeId;
use crate::execution::forward::ForwardHistory;
use crate::execution::ownership::Ownership;
use crate::execution::value::{
    Destinations, ExecState, Execution, Inputs, OutputSlot, Recipe, StorageState, Value,
};
use crate::layout::Layout;
use crate::runtime::{CatalogDeviceId, Runtime};

struct Shells {
    values: [Option<NonNull<Value>>; 2],
    execution: Option<NonNull<Execution>>,
}

impl Drop for Shells {
    fn drop(&mut self) {
        for ptr in self.values.iter_mut().filter_map(Option::take) {
            // SAFETY: the pointer came from `Rc::into_raw` of a parked unique value.
            drop(unsafe { Rc::from_raw(ptr.as_ptr()) });
        }
        if let Some(ptr) = self.execution.take() {
            // SAFETY: the pointer came from `Rc::into_raw` of a parked unique execution.
            drop(unsafe { Rc::from_raw(ptr.as_ptr()) });
        }
    }
}

thread_local! {
    static SHELLS: RefCell<Shells> = const {
        RefCell::new(Shells {
            values: [None; 2],
            execution: None,
        })
    };
}

#[cfg(any(test, feature = "validation"))]
thread_local! {
    static DISABLED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(any(test, feature = "validation"))]
pub(crate) fn without<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISABLED.with(|disabled| disabled.set(self.0));
        }
    }
    let _restore = Restore(DISABLED.with(|disabled| disabled.replace(true)));
    body()
}

#[inline]
fn disabled() -> bool {
    #[cfg(any(test, feature = "validation"))]
    {
        DISABLED.with(Cell::get)
    }
    #[cfg(not(any(test, feature = "validation")))]
    {
        false
    }
}

#[inline]
pub(super) fn allocate_value(value: Value) -> Rc<Value> {
    let Some(ptr) = take_value() else {
        return Rc::new(value);
    };
    // SAFETY: `ptr` is the value slot of a unique parked `Rc` with no weak refs.
    // Its storage is already on-sheet and it has no execution. Drop that occupant,
    // write the new value, and rebuild the same `Rc` header (strong count 1).
    unsafe {
        let raw = ptr.as_ptr();
        ptr::drop_in_place(raw);
        ptr::write(raw, value);
        Rc::from_raw(raw)
    }
}

/// The on-sheet output of `execution`. A parked value is overwritten field by field, so
/// the layout is copied once, into the heap, and no whole value moves.
pub(super) fn allocate_output(
    (runtime, execution): (&Runtime, &Rc<Execution>),
    (dtype, layout, device): (CatalogDtypeId, &Layout, CatalogDeviceId),
) -> Rc<Value> {
    let Some(ptr) = take_value() else {
        return Rc::new(Value {
            ownership: Ownership::new(),
            runtime: Some(Runtime::clone(runtime)),
            dtype,
            layout: layout.clone(),
            device,
            storage: RefCell::new(StorageState::OnSheet),
            execution: Some(Rc::clone(execution)),
            #[cfg(test)]
            output_ordinal: 0,
        });
    };

    // SAFETY: `ptr` is the value slot of a unique parked `Rc` with no weak refs, so this
    // is the only access. The occupant is a valid value; each assignment drops its field.
    let value = unsafe { &mut *ptr.as_ptr() };
    value.ownership = Ownership::new();
    value.runtime = Some(Runtime::clone(runtime));
    value.dtype = dtype;
    value.layout.clone_from(layout);
    value.device = device;
    *value.storage.get_mut() = StorageState::OnSheet;
    value.execution = Some(Rc::clone(execution));
    #[cfg(test)]
    {
        value.output_ordinal = 0;
    }

    // SAFETY: the same pointer `Rc::into_raw` produced when the value was parked.
    unsafe { Rc::from_raw(ptr.as_ptr()) }
}

/// A deferred execution over `inputs`, in the parked shell when one is available.
/// The parked occupant is rewritten field by field, so the recipe moves once, into
/// its slot.
pub(super) fn allocate_execution(
    inputs: Inputs,
    destinations: Destinations,
    recipe: Recipe,
) -> Rc<Execution> {
    let history = ForwardHistory::from_inputs(inputs.as_ref());
    let Some(ptr) = take_execution() else {
        return Rc::new(Execution {
            forward_history: Cell::new(history),
            inputs: RefCell::new(inputs),
            destinations,
            state: Cell::new(ExecState::OnSheet),
            failure: RefCell::new(None),
            recipe: Cell::new(Some(recipe)),
            tracked: Cell::new(false),
            ordinal: Cell::new(0),
        });
    };

    // SAFETY: `ptr` is the execution slot of a unique parked `Rc` with no weak refs, so
    // this is the only access. The occupant is a valid execution whose inputs and output
    // weaks were cleared; each assignment drops its field.
    let execution = unsafe { &mut *ptr.as_ptr() };
    *execution.forward_history.get_mut() = history;
    *execution.inputs.get_mut() = inputs;
    execution.destinations = destinations;
    *execution.state.get_mut() = ExecState::OnSheet;
    *execution.failure.get_mut() = None;
    *execution.recipe.get_mut() = Some(recipe);
    *execution.tracked.get_mut() = false;
    *execution.ordinal.get_mut() = 0;

    // SAFETY: the same pointer `Rc::into_raw` produced when the execution was parked.
    unsafe { Rc::from_raw(ptr.as_ptr()) }
}

pub(crate) fn retire_value(value: Rc<Value>) {
    if disabled() || Rc::strong_count(&value) != 1 {
        return;
    }

    let raw = Rc::into_raw(value);
    // SAFETY: `into_raw` yields the unique strong owner's value address. The
    // execution may hold the output `Weak` back to this allocation; that weak
    // is not upgraded while the execution field is taken. `Value` is owner-local.
    let execution = unsafe { (*raw.cast_mut()).execution.take() };
    // SAFETY: `raw` is the same `into_raw` pointer; the strong count is still 1.
    let mut value = unsafe { Rc::from_raw(raw) };

    if let Some(execution) = execution {
        if execution.output_count() <= 4 {
            execution.clear_output(raw);
        }
        retire_execution(execution);
    }

    if Rc::strong_count(&value) != 1 || Rc::weak_count(&value) != 0 || value_parked() {
        return;
    }

    {
        let Some(inner) = Rc::get_mut(&mut value) else {
            return;
        };
        inner.release_unique_storage();
        inner.detach_runtime();
    }

    let raw = Rc::into_raw(value);
    // SAFETY: `into_raw` returns the value address of the unique `Rc` just consumed.
    let ptr = unsafe { NonNull::new_unchecked(raw.cast_mut()) };
    store_value(ptr);
}

fn retire_execution(mut execution: Rc<Execution>) {
    if Rc::strong_count(&execution) != 1
        || Rc::weak_count(&execution) != 0
        || execution.output_count() > 4
        || execution_parked()
    {
        return;
    }

    {
        let Some(inner) = Rc::get_mut(&mut execution) else {
            return;
        };
        inner.neutralize();
    }

    if Rc::weak_count(&execution) != 0 || execution_parked() {
        return;
    }

    let raw = Rc::into_raw(execution);
    // SAFETY: `into_raw` returns the execution address of the unique `Rc` just consumed.
    let ptr = unsafe { NonNull::new_unchecked(raw.cast_mut()) };
    store_execution(ptr);
}

fn take_value() -> Option<NonNull<Value>> {
    if disabled() {
        return None;
    }
    SHELLS.with(|shells| shells.borrow_mut().values.iter_mut().find_map(Option::take))
}

fn take_execution() -> Option<NonNull<Execution>> {
    if disabled() {
        return None;
    }
    SHELLS.with(|shells| shells.borrow_mut().execution.take())
}

fn value_parked() -> bool {
    SHELLS.with(|shells| shells.borrow().values.iter().all(Option::is_some))
}

fn execution_parked() -> bool {
    SHELLS.with(|shells| shells.borrow().execution.is_some())
}

fn store_value(ptr: NonNull<Value>) {
    let occupied = SHELLS.with(|shells| {
        let mut shells = shells.borrow_mut();
        let Some(slot) = shells.values.iter_mut().find(|slot| slot.is_none()) else {
            return true;
        };
        *slot = Some(ptr);
        false
    });

    if occupied {
        // SAFETY: `ptr` still owns a unique parked value that did not fit the bounded slots.
        drop(unsafe { Rc::from_raw(ptr.as_ptr()) });
    }
}

fn store_execution(ptr: NonNull<Execution>) {
    let occupied = SHELLS.with(|shells| {
        let mut shells = shells.borrow_mut();
        if shells.execution.is_some() {
            return true;
        }
        shells.execution = Some(ptr);
        false
    });

    if occupied {
        // SAFETY: `ptr` still owns a unique parked execution that did not fit the bounded slots.
        drop(unsafe { Rc::from_raw(ptr.as_ptr()) });
    }
}

/// Reuses the short multi-output backing before its replacement is constructed.
pub(super) fn take_output_slots(count: usize) -> Option<Box<[OutputSlot]>> {
    if disabled() {
        return None;
    }
    SHELLS.with(|shells| {
        let mut shells = shells.borrow_mut();
        let pointer = shells.execution.as_mut()?;
        // SAFETY: the parked execution owns the only strong reference, has no
        // weak references, and cannot be published until allocate_execution.
        let execution = unsafe { pointer.as_mut() };

        if !matches!(&execution.destinations, Destinations::Many(slots) if slots.len() == count) {
            return None;
        }

        let Destinations::Many(slots) = mem::replace(
            &mut execution.destinations,
            Destinations::Many(Box::new([])),
        ) else {
            unreachable!("matched multi-output destinations")
        };

        Some(slots)
    })
}

#[cfg(test)]
mod tests;
