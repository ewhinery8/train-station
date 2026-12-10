//! Stacks of linear layers: a plain [`Feedforward`] (the MLP body and the transformer's
//! feed-forward sublayer) and a pre-normalized [`ResidualFeedforward`] (`x + f(norm(x))`).
use train_station::{Tensor, TensorError};

use super::Activation;
use super::linear::{Linear, LinearShape};
use super::norm::LayerNorm;
use crate::ExampleError;
use crate::store::{Builder, Parameters};

/// A `torch.nn.Sequential` of [`Linear`] layers and activations: `widths = [in, h1, ..., out]`
/// gives `widths.len() - 1` linear layers with the activation between consecutive layers and
/// none after the last.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Feedforward {
    pub layers: Vec<Linear>,
    pub activation: Activation,
}

impl Feedforward {
    pub fn new(
        builder: &mut Builder,
        name: &str,
        (widths, activation): (&[usize], Activation),
    ) -> Result<Self, ExampleError> {
        let layers = widths
            .windows(2)
            .enumerate()
            .map(|(index, pair)| {
                let shape = LinearShape {
                    input: pair[0],
                    output: pair[1],
                    bias: true,
                };
                Linear::new(builder, &format!("{name}.{index}"), shape)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { layers, activation })
    }

    /// `[..., in] -> [..., out]`.
    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let mut hidden = input.clone();

        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(store, &hidden)?;
            if index + 1 < self.layers.len() {
                hidden = self.activation.apply(&hidden)?;
            }
        }

        Ok(hidden)
    }
}

/// `y = x + feedforward(layer_norm(x))` with a `[width, hidden, width]` feed-forward. The
/// identity path carries the gradient past the layer unchanged.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ResidualFeedforward {
    pub norm: LayerNorm,
    pub inner: Feedforward,
}

impl ResidualFeedforward {
    pub fn new(
        builder: &mut Builder,
        name: &str,
        (width, hidden, activation): (usize, usize, Activation),
    ) -> Result<Self, ExampleError> {
        Ok(Self {
            norm: LayerNorm::new(builder, &format!("{name}.norm"), width)?,
            inner: Feedforward::new(
                builder,
                &format!("{name}.inner"),
                (&[width, hidden, width], activation),
            )?,
        })
    }

    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let update = self
            .inner
            .forward(store, &self.norm.forward(store, input)?)?;
        input.add(&update)
    }
}
