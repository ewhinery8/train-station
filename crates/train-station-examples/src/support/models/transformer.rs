//! The Transformer model for the repeating-token task: `[batch, 8]` token ids to
//! `[batch, 8, 8]` next-token logits.
use train_station::{Arange, Tensor, TensorError};

use crate::ExampleError;
use crate::layers::Activation;
use crate::layers::attention::{AttentionMask, MultiheadAttention};
use crate::layers::embedding::Embedding;
use crate::layers::feedforward::ResidualFeedforward;
use crate::layers::linear::Linear;
use crate::layers::norm::LayerNorm;
use crate::store::{Builder, Parameters};
use crate::tasks::REPEAT_CONTEXT;

/// Distinct tokens of the generated sequences.
pub const VOCABULARY: usize = 8;
const WIDTH: usize = 64;
/// Attention heads: 4 heads of 16 features.
const HEADS: usize = 4;
/// Feed-forward hidden width, 4 times the model width.
const FEEDFORWARD: usize = 4 * WIDTH;

/// Token and position embeddings, one pre-norm causal attention block, one residual
/// feed-forward block, a final layer norm and an output projection that reuses the token table
/// (the same [`Param`](crate::store::Param), so one parameter receives both gradients).
pub struct Transformer {
    tokens: Embedding,
    positions: Embedding,
    attention_norm: LayerNorm,
    attention: MultiheadAttention,
    feedforward: ResidualFeedforward,
    final_norm: LayerNorm,
    output: Linear,
}

impl Transformer {
    pub fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let tokens = Embedding::new(builder, "tokens", (VOCABULARY, WIDTH))?;
        let feedforward = (WIDTH, FEEDFORWARD, Activation::Gelu);

        Ok(Self {
            tokens,
            positions: Embedding::new(builder, "positions", (REPEAT_CONTEXT, WIDTH))?,
            attention_norm: LayerNorm::new(builder, "attention_norm", WIDTH)?,
            attention: MultiheadAttention::new(builder, "attention", (WIDTH, HEADS))?,
            feedforward: ResidualFeedforward::new(builder, "feedforward", feedforward)?,
            final_norm: LayerNorm::new(builder, "final_norm", WIDTH)?,
            output: Linear {
                weight: tokens.table,
                bias: None,
            },
        })
    }

    pub fn forward(&self, store: &Parameters, tokens: &Tensor) -> Result<Tensor, TensorError> {
        let length = tokens.shape()[1];
        let places = Tensor::arange(Arange::new(0i64, length as i64, 1))?;

        // [B, T, W] + [T, W]: positional information is added, not learned per sample.
        let embedded = self
            .tokens
            .forward(store, tokens)?
            .add(&self.positions.forward(store, &places)?)?;
        let normalized = self.attention_norm.forward(store, &embedded)?;
        let attended = self
            .attention
            .forward(store, (&normalized, AttentionMask::Causal))?;
        let hidden = self.feedforward.forward(store, &embedded.add(&attended)?)?;

        self.output
            .forward(store, &self.final_norm.forward(store, &hidden)?)
    }
}
