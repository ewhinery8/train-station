//! The MLP model for the ring task: `[batch, 2]` points to `[batch, 2]` class logits.
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::layers::Activation;
use crate::layers::feedforward::Feedforward;
use crate::store::{Builder, Parameters};
use crate::tasks::RING_CLASSES;

/// Two hidden layers of 64 units: `2 -> 64 -> 64 -> 2` with a tanh between layers.
pub struct Mlp {
    body: Feedforward,
}

impl Mlp {
    pub fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let widths = [2, 64, 64, RING_CLASSES];
        Ok(Self {
            body: Feedforward::new(builder, "mlp", (&widths, Activation::Tanh))?,
        })
    }

    pub fn forward(&self, store: &Parameters, points: &Tensor) -> Result<Tensor, TensorError> {
        self.body.forward(store, points)
    }
}
