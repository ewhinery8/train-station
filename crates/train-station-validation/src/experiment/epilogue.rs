//! Explicit, no-grad Matmul/Add/ReLU lowering for the frozen biased Linear recipe.

use std::cell::RefCell;

use train_station::operation::TensorSpec;
use train_station::ops::{Add, Matmul, Relu};
use train_station::plan::Fusion;
use train_station::{Runtime, Tensor, TensorError};

thread_local! {
    static OWNER: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

pub(crate) fn with_fusion<T>(runtime: &Runtime, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<Runtime>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OWNER.replace(self.0.take());
        }
    }
    let _restore = Restore(OWNER.replace(Some(runtime.clone())));
    body()
}

pub(crate) fn apply(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor, TensorError> {
    OWNER.with_borrow(|owner| {
        let Some(runtime) = owner else {
            return input.linear(weight, Some(bias))?.relu();
        };
        let weight = weight.transpose(0, 1)?;
        let mut builder = Fusion::builder(runtime);
        let mut slots = Vec::with_capacity(3);

        for tensor in [input, &weight, bias] {
            slots.push(builder.input(TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            ))?);
        }

        let product = builder.operation(Matmul::new(false, false), &slots[..2])?[0];
        let biased = builder.operation(Add, &[product, slots[2]])?[0];
        let output = builder.operation(Relu, &[biased])?[0];
        let fusion = builder.finish(&[output])?;
        let mut values = fusion.apply(runtime, &[input, &weight, bias])?;

        Ok(values.remove(0))
    })
}

#[cfg(test)]
mod tests;
