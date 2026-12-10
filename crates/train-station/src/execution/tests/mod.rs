pub(super) mod dispatch_contract;
pub(super) mod dispatch_tests;
pub(super) mod exact_replay;
pub(super) mod fusion;

use std::cell::RefCell;
use std::rc::Rc;
use std::thread;

use super::value::{
    DeferredOutput, Destinations, ExecState, Execution, Inputs, OutputSlot, ReadyValue, Recipe,
    StorageState, Value,
};
use crate::dtype::{CatalogDtypeId, F32_DTYPE};
use crate::layout::Layout;
use crate::memory::AllocationRequest;
use crate::runtime::{BuiltinCpuProvider, DeviceInstance, Runtime};

mod forward;
mod selection_memo;
mod selection_memo_parity;

const CHAIN_LEN: usize = 100_000;
const SMALL_STACK: usize = 512 * 1024;

struct DeferredParts {
    runtime: Runtime,
    dtype: CatalogDtypeId,
    layout: Layout,
    device: DeviceInstance,
}

fn finish_named(execution: &Rc<Execution>, parts: DeferredParts, ordinal: usize) -> Rc<Value> {
    let output = Rc::new(Value {
        ownership: super::ownership::Ownership::new(),
        runtime: Some(parts.runtime),
        dtype: parts.dtype,
        layout: parts.layout,
        device: parts.device.id(),
        storage: RefCell::new(StorageState::OnSheet),
        execution: Some(Rc::clone(execution)),
        output_ordinal: ordinal,
    });
    execution.set_output(ordinal, &output);
    output
}

fn deferred_unary(input: Rc<Value>) -> Rc<Value> {
    let runtime = Runtime::clone(input.runtime());
    let dtype = input.dtype();
    let layout = input.layout().clone();
    let device = *input.device();

    let execution = Execution::new(
        Inputs::One([input]),
        Destinations::One {
            value: std::cell::Cell::new(None),
            dtype,
        },
        Recipe::PassThrough,
    );

    finish_named(
        &execution,
        DeferredParts {
            runtime,
            dtype,
            layout,
            device,
        },
        0,
    )
}

fn deferred_binary(left: Rc<Value>, right: Rc<Value>) -> Rc<Value> {
    let runtime = Runtime::clone(left.runtime());
    let dtype = left.dtype();
    let layout = left.layout().clone();
    let device = *left.device();

    let execution = Execution::new(
        Inputs::Two([left, right]),
        Destinations::One {
            value: std::cell::Cell::new(None),
            dtype,
        },
        Recipe::PassThrough,
    );

    finish_named(
        &execution,
        DeferredParts {
            runtime,
            dtype,
            layout,
            device,
        },
        0,
    )
}

fn deferred_split(input: Rc<Value>) -> (Rc<Value>, Rc<Value>) {
    let runtime = Runtime::clone(input.runtime());
    let dtype = input.dtype();
    let device = *input.device();
    let first_layout = input.layout().clone();
    let second_layout = input.layout().clone();

    let execution = Execution::new(
        Inputs::One([input]),
        Destinations::Many(Box::new([
            OutputSlot {
                value: std::cell::Cell::new(None),
                spec: DeferredOutput {
                    dtype,
                    layout: first_layout.clone(),
                    device,
                },
            },
            OutputSlot {
                value: std::cell::Cell::new(None),
                spec: DeferredOutput {
                    dtype,
                    layout: second_layout.clone(),
                    device,
                },
            },
        ])),
        Recipe::PassThrough,
    );

    let first = finish_named(
        &execution,
        DeferredParts {
            runtime: Runtime::clone(&runtime),
            dtype,
            layout: first_layout,
            device,
        },
        0,
    );

    let second = finish_named(
        &execution,
        DeferredParts {
            runtime,
            dtype,
            layout: second_layout,
            device,
        },
        1,
    );

    (first, second)
}

fn ready_f32_scalar() -> Rc<Value> {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("install builtin cpu")
        .build()
        .expect("build runtime");

    let dtype = runtime
        .catalog()
        .lookup_dtype(F32_DTYPE.identity())
        .expect("f32");
    let layout = Layout::scalar(F32_DTYPE.element_stride()).expect("scalar layout");
    let device = *runtime.cpu_device().expect("cpu device");

    let mut allocation = runtime
        .pool()
        .checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: F32_DTYPE.width(),
            alignment: F32_DTYPE.alignment(),
            device,
        })
        .expect("checkout scalar");
    // SAFETY: exclusive allocation of one aligned native f32.
    unsafe { allocation.as_mut_ptr().cast::<f32>().write(1.0) };

    Value::ready(ReadyValue {
        runtime,
        dtype,
        layout,
        device,
        lease: allocation.into_lease(),
    })
}

fn drop_deferred_chain() {
    let mut current = ready_f32_scalar();

    for _ in 0..CHAIN_LEN {
        current = deferred_unary(current);
    }

    drop(current);
}

fn drop_shared_diamond() {
    let leaf = ready_f32_scalar();
    let shared = deferred_unary(Rc::clone(&leaf));
    let left = deferred_unary(Rc::clone(&shared));
    let right = deferred_unary(shared);
    drop(deferred_binary(left, right));
    drop(leaf);
}

fn dropped_sibling_retains_spec() {
    let leaf = ready_f32_scalar();
    let leaf_lease = Value::realize(&leaf).expect("ready realize");
    let (kept, dropped) = deferred_split(Rc::clone(&leaf));
    let execution = Rc::clone(kept.execution.as_ref().expect("split execution"));

    assert_eq!(kept.output_ordinal(), 0);
    assert_eq!(dropped.output_ordinal(), 1);
    drop(dropped);
    assert_eq!(execution.output_count(), 2);
    assert_eq!(execution.output_dtype(1), Some(kept.dtype()));
    assert_eq!(execution.output_numel(1), Some(leaf.layout().numel()));

    assert_eq!(execution.state(), ExecState::OnSheet);

    let lease = Value::realize(&kept).expect("kept sibling");
    assert_eq!(lease.as_ptr(), leaf_lease.as_ptr());
    assert!(kept.is_ready());
    assert_eq!(execution.state(), ExecState::InTheClear);
}

fn graph_drop_gate() {
    thread_local! {
        static FINAL_VALUE: RefCell<Option<Rc<Value>>> = const { RefCell::new(None) };
    }

    // Initialize before graph teardown to exercise destruction after other TLS.
    FINAL_VALUE.with(|slot| assert!(slot.borrow().is_none()));
    drop_deferred_chain();
    drop_shared_diamond();
    dropped_sibling_retains_spec();

    let mut current = ready_f32_scalar();
    let original_input = Rc::downgrade(&current);
    for _ in 0..CHAIN_LEN {
        current = deferred_unary(current);
    }

    Value::realize(&current).expect("long-chain realization");
    assert!(original_input.upgrade().is_none());

    FINAL_VALUE.with(|slot| *slot.borrow_mut() = Some(deferred_unary(current)));
}

#[test]
fn value_execution() {
    thread::Builder::new()
        .name("value-execution-drop".into())
        .stack_size(SMALL_STACK)
        .spawn(graph_drop_gate)
        .expect("spawn small-stack thread")
        .join()
        .expect("small-stack value execution gate");
}

#[test]
fn retired_sibling_shell_cannot_receive_later_publication() {
    let (kept, dropped) = deferred_split(ready_f32_scalar());
    let retired_pointer = Rc::as_ptr(&dropped);
    let execution = kept.execution().expect("split execution");
    let Destinations::Many(slots) = &execution.destinations else {
        unreachable!("split destinations")
    };
    let slots_pointer = slots.as_ptr();
    let sibling_dtype = slots[1].spec.dtype;
    let sibling_numel = slots[1].spec.layout.numel();

    super::shell::retire_value(dropped);
    assert!(super::value::output_value(&slots[1].value).is_none());
    assert_eq!(execution.output_dtype(1), Some(sibling_dtype));
    assert_eq!(execution.output_numel(1), Some(sibling_numel));

    let replacement = ready_f32_scalar();
    assert_eq!(
        Rc::as_ptr(&replacement),
        retired_pointer,
        "reuse value shell"
    );
    let replacement_lease = Value::realize(&replacement).expect("replacement lease");
    Value::eval(&kept).expect("publish kept sibling");
    assert_eq!(
        Value::realize(&replacement)
            .expect("unchanged replacement")
            .as_ptr(),
        replacement_lease.as_ptr(),
        "old invocation cannot publish into the replacement value"
    );

    super::shell::retire_value(replacement);
    super::shell::retire_value(kept);
    let slots = super::shell::take_output_slots(2).expect("reuse output backing");
    assert_eq!(slots.as_ptr(), slots_pointer);
    assert!(slots.iter().all(|slot| slot.value.take().is_none()));
    assert_eq!(slots[1].spec.dtype, sibling_dtype);
    assert_eq!(slots[1].spec.layout.numel(), sibling_numel);
}

#[test]
fn disabled_shell_reuse_keeps_parked_values_and_output_backing_untouched() {
    thread::spawn(|| {
        let (kept, dropped) = deferred_split(ready_f32_scalar());
        let retired_pointer = Rc::as_ptr(&dropped);
        let Destinations::Many(slots) = &kept.execution().unwrap().destinations else {
            unreachable!("split destinations")
        };
        let slots_pointer = slots.as_ptr();
        super::shell::retire_value(dropped);

        super::shell::without(|| {
            let replacement = ready_f32_scalar();
            assert_ne!(Rc::as_ptr(&replacement), retired_pointer);
            let lease = Value::realize(&replacement).unwrap();
            Value::eval(&kept).unwrap();
            assert_eq!(
                Value::realize(&replacement).unwrap().as_ptr(),
                lease.as_ptr()
            );
            super::shell::retire_value(replacement);
        });

        let reused = ready_f32_scalar();
        assert_eq!(Rc::as_ptr(&reused), retired_pointer);
        super::shell::retire_value(reused);
        super::shell::retire_value(kept);

        super::shell::without(|| {
            assert!(super::shell::take_output_slots(2).is_none());
            let (first, second) = deferred_split(ready_f32_scalar());
            Value::eval(&first).unwrap();
            Value::eval(&second).unwrap();
            super::shell::retire_value(first);
            super::shell::retire_value(second);
        });

        let slots = super::shell::take_output_slots(2).expect("original parked output backing");
        assert_eq!(slots.as_ptr(), slots_pointer);
        assert!(slots.iter().all(|slot| slot.value.take().is_none()));
    })
    .join()
    .unwrap();
}
