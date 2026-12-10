//! Layout-only views of a value that share its storage without copying.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::execution::ownership::Ownership;
use crate::execution::shell::allocate_value;
use crate::execution::value::{
    Destinations, Execution, Inputs, ReadyValue, Recipe, StorageState, Value,
};
use crate::layout::Layout;
use crate::runtime::Runtime;

impl Value {
    pub(crate) fn alias_layout(source: &Rc<Self>, layout: Layout) -> Rc<Self> {
        if let Some(lease) = source.ready_lease() {
            return Self::ready(ReadyValue {
                runtime: Runtime::clone(source.runtime()),
                dtype: source.dtype(),
                layout,
                device: *source.device(),
                lease,
            });
        }
        deferred(source, layout, Recipe::PassThrough)
    }
}

fn deferred(source: &Rc<Value>, layout: Layout, recipe: Recipe) -> Rc<Value> {
    let dtype = source.dtype();
    let device = *source.device();

    let execution = Execution::new(
        Inputs::One([Rc::clone(source)]),
        Destinations::One {
            value: Cell::new(None),
            #[cfg(test)]
            dtype,
        },
        recipe,
    );

    let output = allocate_value(Value {
        ownership: Ownership::new(),
        runtime: Some(Runtime::clone(source.runtime())),
        dtype,
        layout,
        device: device.id(),
        storage: RefCell::new(StorageState::OnSheet),
        execution: Some(Rc::clone(&execution)),
        #[cfg(test)]
        output_ordinal: 0,
    });

    execution.set_output(0, &output);
    execution.admit_forward(source.runtime());

    output
}
