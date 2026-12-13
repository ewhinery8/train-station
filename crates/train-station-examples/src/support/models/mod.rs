//! The four models of the tutorials ([`Mlp`], [`Cnn`], [`Gru`], [`Transformer`]), each a struct
//! of layers plus a `forward`, and the generated task each one learns. A model owns [`Param`](crate::store::Param)
//! handles, never Tensors: its parameters live in the [`Parameters`] its [`Builder`] produced.
//! [`Model`] only selects one of the four at run time (`training_loop --model`); the structs
//! are ordinary application code.
mod cnn;
mod gru;
mod mlp;
mod transformer;

pub use cnn::Cnn;
pub use gru::Gru;
pub use mlp::Mlp;
pub use transformer::{Transformer, VOCABULARY};

use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::data::Stream;
use crate::layers::Mode;
use crate::store::{Builder, Parameters};
use crate::tasks::{
    BAR_CLASSES, REPEAT_CONTEXT, REPEAT_PERIOD, RING_CLASSES, SIGNAL_CLASSES, bars, repeats, rings,
    signals,
};

/// Image noise of the line-image task.
const IMAGE_NOISE: f32 = 0.3;
/// Steps of a delayed-recall sequence.
const SEQUENCE_STEPS: usize = 16;
/// First input position whose next token is determined by an earlier token.
const FIRST_SCORED: usize = REPEAT_PERIOD - 1;
const SCORED: usize = REPEAT_CONTEXT - FIRST_SCORED;

/// Which model, and with it which generated task.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Architecture {
    Mlp,
    Cnn,
    Gru,
    Transformer,
}

impl Architecture {
    pub const ALL: [Self; 4] = [Self::Mlp, Self::Cnn, Self::Gru, Self::Transformer];

    /// The `--model` spelling.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::Cnn => "cnn",
            Self::Gru => "gru",
            Self::Transformer => "transformer",
        }
    }

    pub fn parse(name: &str) -> Result<Self, ExampleError> {
        Self::ALL
            .into_iter()
            .find(|architecture| architecture.name() == name)
            .ok_or_else(|| {
                ExampleError::Argument(format!("`{name}` is not one of mlp, cnn, gru, transformer"))
            })
    }

    /// Number of classes a prediction chooses between.
    #[inline]
    pub const fn classes(self) -> usize {
        match self {
            Self::Mlp => RING_CLASSES,
            Self::Cnn => BAR_CLASSES,
            Self::Gru => SIGNAL_CLASSES,
            Self::Transformer => VOCABULARY,
        }
    }

    /// `count` generated samples: inputs shaped for the model and I64 labels with one entry
    /// per row of its logits (`[count]`, or `[count, 6]` scored positions for the transformer).
    pub fn samples(
        self,
        stream: &mut Stream,
        count: usize,
    ) -> Result<(Tensor, Tensor), TensorError> {
        match self {
            Self::Mlp => rings(stream, count),
            Self::Cnn => bars(stream, (count, IMAGE_NOISE)),
            Self::Gru => signals(stream, (count, SEQUENCE_STEPS)),
            Self::Transformer => {
                let (tokens, next) = repeats(stream, (count, VOCABULARY))?;
                let scored = next.narrow(1, FIRST_SCORED as i64, SCORED)?;
                Ok((tokens, scored.contiguous()?))
            }
        }
    }
}

/// One of the four models.
pub enum Model {
    Mlp(Mlp),
    Cnn(Cnn),
    Gru(Gru),
    Transformer(Transformer),
}

impl Model {
    pub fn new(architecture: Architecture, builder: &mut Builder) -> Result<Self, ExampleError> {
        Ok(match architecture {
            Architecture::Mlp => Self::Mlp(Mlp::new(builder)?),
            Architecture::Cnn => Self::Cnn(Cnn::new(builder)?),
            Architecture::Gru => Self::Gru(Gru::new(builder)?),
            Architecture::Transformer => Self::Transformer(Transformer::new(builder)?),
        })
    }

    /// Logits `[rows, classes]` with one row per label of [`Architecture::samples`]. `mode`
    /// matters only to the CNN's batch normalization.
    pub fn forward(
        &self,
        store: &mut Parameters,
        (inputs, mode): (&Tensor, Mode),
    ) -> Result<Tensor, TensorError> {
        match self {
            Self::Mlp(model) => model.forward(store, inputs),
            Self::Cnn(model) => model.forward(store, (inputs, mode)),
            Self::Gru(model) => model.forward(store, inputs),
            Self::Transformer(model) => {
                let logits = model.forward(store, inputs)?; // [B, 8, V]
                let batch = logits.shape()[0];
                let scored = logits.narrow(1, FIRST_SCORED as i64, SCORED)?;
                scored.contiguous()?.reshape(&[batch * SCORED, VOCABULARY])
            }
        }
    }
}
