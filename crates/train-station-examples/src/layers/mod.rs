//! Layers written the way an application writes them: a small struct of [`Param`] handles plus
//! a `forward` that composes public Tensor operations. A layer owns no Tensor (the
//! [`Parameters`](crate::store::Parameters) container does), has no trait, and registers
//! nothing; a model is a struct of layers whose `forward` calls them in order (see `models`).
//! The names follow `torch.nn`: [`linear::Linear`], [`conv::Conv2d`], [`norm::LayerNorm`],
//! [`attention::MultiheadAttention`] and so on.
//!
//! [`Param`]: crate::store::Param
pub mod attention;
pub mod composed;
pub mod conv;
pub mod dropout;
pub mod embedding;
pub mod feedforward;
pub mod linear;
pub mod norm;
pub mod pooling;
pub mod recurrent;

use train_station::{GeluApproximation, Tensor, TensorError};

/// Which behavior the application selects for a call. Nothing in the library infers it:
/// batch normalization and dropout read this value and nothing else.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Mode {
    /// Use batch statistics, update running statistics, apply dropout.
    Train,
    /// Use running statistics, change no state, skip dropout.
    Inference,
}

/// Pointwise nonlinearity between linear layers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Activation {
    Relu,
    Gelu,
    Tanh,
}

impl Activation {
    pub fn apply(self, input: &Tensor) -> Result<Tensor, TensorError> {
        match self {
            Self::Relu => input.relu(),
            Self::Gelu => input.gelu(GeluApproximation::Tanh),
            Self::Tanh => input.tanh(),
        }
    }

    /// The name stored in a model manifest.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Relu => "relu",
            Self::Gelu => "gelu-tanh",
            Self::Tanh => "tanh",
        }
    }
}
