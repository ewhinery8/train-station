//! Multi-head attention around the fused scaled dot-product kernel.
//!
//! Every entry is a composition of registered operations, so gradients are the
//! operations' own: the projections are [`Tensor::matmul`] products, the heads are views
//! of their results, the masks reach the kernel as one broadcast operand, and the only
//! copy is the head merge before the output projection.

mod cache;
mod decode;
mod masks;
mod project;

#[cfg(test)]
mod tests;

pub use cache::KeyValueCache;

use crate::{AttentionOptions, ErrorKind, Tensor, TensorError};

/// One projection: a `[outputs, inputs]` weight and an optional `[outputs]` bias.
#[derive(Clone, Copy, Debug)]
pub struct Projection<'a> {
    /// `[outputs, inputs]`.
    pub weight: &'a Tensor,
    /// `[outputs]`, or none.
    pub bias: Option<&'a Tensor>,
}

impl<'a> Projection<'a> {
    /// A projection with the given `weight` and optional `bias`.
    #[inline]
    pub const fn new(weight: &'a Tensor, bias: Option<&'a Tensor>) -> Self {
        Self { weight, bias }
    }
}

/// The query, key and value projections of [`MultiHeadAttention`].
#[derive(Clone, Copy, Debug)]
pub enum InProjection<'a> {
    /// One `[3E, E]` weight, with an optional `[3E]` bias, whose rows are the query, key
    /// and value projections in that order. Keys and values are `E` wide and carry as
    /// many heads as the query.
    Packed(Projection<'a>),
    /// A `[E, E]` query weight, a `[Hkv·D, Ek]` key weight and a `[Hkv·D, Ev]` value
    /// weight, for `Hkv` key/value heads of depth `D = E / H`.
    Separate {
        /// `[E, E]`.
        query: Projection<'a>,
        /// `[Hkv·D, Ek]`.
        key: Projection<'a>,
        /// `[Hkv·D, Ev]`.
        value: Projection<'a>,
    },
}

/// Multi-head attention (`torch.nn.MultiheadAttention`): the weights and options, applied
/// to batch-first `[B, L, E]` operands. Every entry also takes unbatched `[L, E]` operands
/// and then returns `[L, E]`.
///
/// A query of head `h` scores the keys of key/value head `h · Hkv / H`, scaled by
/// `1 / sqrt(D)` on the query, and its output row is the softmax-weighted sum of that
/// head's values; the merged heads go through the output projection.
///
/// Masks follow [`Tensor::scaled_dot_product_attention_with`]: a true Boolean element
/// takes part, a float element is added to its score, and a float element of exactly
/// negative infinity excludes its pair. An excluded pair is never read: no output or
/// gradient depends on what its key, value or score hold. PyTorch's version uses the
/// reverse Boolean convention, so a mask ported from it must be inverted.
#[derive(Clone, Copy, Debug)]
pub struct MultiHeadAttention<'a> {
    input: InProjection<'a>,
    output: Projection<'a>,
    heads: usize,
    key_value_heads: usize,
    mask: Option<&'a Tensor>,
    key_mask: Option<&'a Tensor>,
    causal: bool,
}

impl<'a> MultiHeadAttention<'a> {
    /// `heads` query heads over an `[E, E]` output projection; no mask, as many key/value
    /// heads as query heads.
    #[inline]
    pub const fn new(heads: usize, input: InProjection<'a>, output: Projection<'a>) -> Self {
        Self {
            input,
            output,
            heads,
            key_value_heads: heads,
            mask: None,
            key_mask: None,
            causal: false,
        }
    }

    /// Grouped-query attention: `heads` key/value heads, a divisor of the head count,
    /// each serving a run of consecutive query heads without being repeated. One is
    /// multi-query attention. Needs [`InProjection::Separate`].
    #[inline]
    pub const fn with_key_value_heads(mut self, heads: usize) -> Self {
        self.key_value_heads = heads;
        self
    }

    /// Sets the attention mask: a Boolean or float tensor that broadcasts, right-aligned, to
    /// `[B, H, L, S]`.
    #[inline]
    pub const fn with_mask(mut self, mask: Option<&'a Tensor>) -> Self {
        self.mask = mask;
        self
    }

    /// Sets the key mask: a Boolean `[B, S]` tensor whose true elements mark real keys. A
    /// false key is excluded from every query of its sequence. `[S]` serves unbatched
    /// operands.
    #[inline]
    pub const fn with_key_mask(mut self, key_mask: Option<&'a Tensor>) -> Self {
        self.key_mask = key_mask;
        self
    }

    /// Causal attention: key `s` is excluded from query `l` when `s > l`, in addition to the
    /// masks.
    #[inline]
    pub const fn with_causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    /// The query, key and value projections.
    #[inline]
    pub const fn input(&self) -> InProjection<'a> {
        self.input
    }

    /// The output projection.
    #[inline]
    pub const fn output(&self) -> Projection<'a> {
        self.output
    }

    /// Query heads.
    #[inline]
    pub const fn heads(&self) -> usize {
        self.heads
    }

    /// Key/value heads.
    #[inline]
    pub const fn key_value_heads(&self) -> usize {
        self.key_value_heads
    }

    /// The attention mask.
    #[inline]
    pub const fn mask(&self) -> Option<&'a Tensor> {
        self.mask
    }

    /// The key mask.
    #[inline]
    pub const fn key_mask(&self) -> Option<&'a Tensor> {
        self.key_mask
    }

    /// Whether keys after the query are excluded.
    #[inline]
    pub const fn causal(&self) -> bool {
        self.causal
    }

    /// Attention of `query` `[B, L, E]` over `memory`, its keys `[B, S, Ek]` and values
    /// `[B, S, Ev]`: `[B, L, E]`.
    ///
    /// Packed projections run one product when the three operands are one tensor, and
    /// two (the query, and the keys with the values) when the keys are the values.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for operands, weights, masks or head counts that do not fit;
    /// otherwise the errors of the composed operations.
    pub fn forward(
        &self,
        query: &Tensor,
        memory: (&Tensor, &Tensor),
    ) -> Result<Tensor, TensorError> {
        let operands = self.operands(query, memory)?;
        let (mask, causal) = self.forward_mask(&operands)?;
        let output = self.attend(&operands, (mask.as_ref(), causal))?;
        project::lowered(output, query.rank() == 2)
    }

    /// Self-attention: `input` `[B, L, E]` is the query, the keys and the values.
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    pub fn self_attention(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        self.forward(input, (input, input))
    }

    /// Cross-attention: `memory` `[B, S, Em]` is the keys and the values.
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    pub fn cross_attention(&self, query: &Tensor, memory: &Tensor) -> Result<Tensor, TensorError> {
        self.forward(query, (memory, memory))
    }

    /// The head width `D` for queries `E` wide.
    fn depth(&self, width: usize) -> Result<usize, TensorError> {
        if self.heads == 0 || width == 0 || !width.is_multiple_of(self.heads) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the query width must be a positive multiple of the head count",
            ));
        }
        if self.key_value_heads == 0 || !self.heads.is_multiple_of(self.key_value_heads) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the key/value head count must divide the head count",
            ));
        }
        if matches!(self.input, InProjection::Packed(_)) && self.key_value_heads != self.heads {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "grouped key/value heads need separate projections",
            ));
        }

        Ok(width / self.heads)
    }

    /// The kernel on head-split operands, the head merge and the output projection.
    fn attend(
        &self,
        operands: &project::Operands,
        masking: (Option<&Tensor>, bool),
    ) -> Result<Tensor, TensorError> {
        let options = AttentionOptions::new()
            .with_causal(masking.1)
            .with_enable_gqa(self.key_value_heads != self.heads);
        let heads = operands.query.scaled_dot_product_attention_with(
            &operands.key,
            &operands.value,
            masking.0,
            options,
        )?;

        self.merged(&heads)
    }

    /// `[B, H, L, D]` head outputs as `[B, L, E]` through the output projection. One
    /// query row is already in merged order; more are copied once.
    fn merged(&self, heads: &Tensor) -> Result<Tensor, TensorError> {
        let &[batch, count, rows, depth] = heads.shape() else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention heads are rank 4",
            ));
        };
        let merged = if rows == 1 {
            heads.reshape(&[batch, 1, count * depth])?
        } else {
            heads
                .transpose(1, 2)?
                .contiguous()?
                .reshape(&[batch, rows, count * depth])?
        };

        self.output.apply(&merged)
    }
}
