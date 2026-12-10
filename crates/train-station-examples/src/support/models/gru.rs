//! The GRU model for the delayed-recall task: `[batch, 16, 2]` sequences to
//! `[batch, 2]` class logits.
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::layers::linear::{Linear, LinearShape};
use crate::layers::recurrent::{CellShape, GruCell, zero_state};
use crate::store::{Builder, Parameters};
use crate::tasks::SIGNAL_CLASSES;

const FEATURES: usize = 2;
const HIDDEN: usize = 64;

/// One GRU cell applied at every step of an ordinary loop, then a linear head on the last
/// state. The cell is one set of parameters used at every step.
pub struct Gru {
    cell: GruCell,
    head: Linear,
}

impl Gru {
    pub fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let cell = CellShape {
            input: FEATURES,
            hidden: HIDDEN,
        };
        let head = LinearShape {
            input: HIDDEN,
            output: SIGNAL_CLASSES,
            bias: true,
        };

        Ok(Self {
            cell: GruCell::new(builder, "gru", cell)?,
            head: Linear::new(builder, "head", head)?,
        })
    }

    pub fn forward(&self, store: &Parameters, sequence: &Tensor) -> Result<Tensor, TensorError> {
        let shape = sequence.shape();
        let mut state = zero_state(shape[0], HIDDEN)?;

        for step in 0..shape[1] {
            let input = sequence.select(1, step as i64)?; // [B, 2], a view
            state = self.cell.forward(store, (&input, &state))?; // [B, 64]
        }

        self.head.forward(store, &state)
    }
}
