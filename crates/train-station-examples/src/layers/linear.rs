//! Linear layer `y = x Wᵀ + b` with `W: [output, input]` (the layout `Tensor::linear` takes).
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::store::{Builder, Param, Parameters};

/// Widths of a [`Linear`] layer and whether it has a bias.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LinearShape {
    pub input: usize,
    pub output: usize,
    pub bias: bool,
}

/// Parameters of one linear layer (`torch.nn.Linear`). Public fields: tying a layer to another
/// layer's parameter is just building the struct from that layer's [`Param`] (see the
/// transformer's tied output layer).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Linear {
    pub weight: Param,
    pub bias: Option<Param>,
}

impl Linear {
    /// Adds `<name>.weight` (normal, `1/sqrt(input)` standard deviation) and, when the shape
    /// has a bias, a zero `<name>.bias`.
    pub fn new(
        builder: &mut Builder,
        name: &str,
        shape: LinearShape,
    ) -> Result<Self, ExampleError> {
        let scale = (shape.input as f32).sqrt().recip();
        let weight = builder.normal(
            &format!("{name}.weight"),
            (&[shape.output, shape.input], scale),
        )?;

        let bias = if shape.bias {
            Some(builder.constant(&format!("{name}.bias"), (&[shape.output], 0.0))?)
        } else {
            None
        };

        Ok(Self { weight, bias })
    }

    /// `[..., input] -> [..., output]`: leading dimensions are batch dimensions.
    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let bias = self.bias.map(|param| store.value(param));
        input.linear(&store.value(self.weight), bias.as_ref())
    }
}
