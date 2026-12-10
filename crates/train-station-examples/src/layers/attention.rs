//! Multi-head attention built from four linear projections and the fused
//! `scaled_dot_product_attention`. Mask polarity: a Bool mask element that is **true takes
//! part**; false positions get zero weight. A query row whose every key is masked has attention
//! output zero (the library's defined result), not NaN, so the layer returns exactly the output
//! bias for that row. That query's gradient is exactly zero, keys masked for every query get
//! exactly zero, and no NaN reaches the other rows or the shared projections.
use train_station::{Arange, AttentionOptions, ErrorKind, Tensor, TensorError};

use super::linear::{Linear, LinearShape};
use crate::ExampleError;
use crate::store::{Builder, Parameters};

/// Which keys each query may use.
#[derive(Clone, Copy)]
pub enum AttentionMask<'a> {
    /// Every key.
    Full,
    /// Key `j` for query `i` only when `j <= i` (the library's fused causal option).
    Causal,
    /// An application-built Bool mask that broadcasts (right-aligned, so a rank-3 mask is
    /// `[heads, queries, keys]`) to `[batch, heads, queries, keys]`; a float mask is the
    /// library's differentiable additive form. Explicit masks and the causal option are
    /// mutually exclusive.
    Explicit(&'a Tensor),
}

/// A Bool `[length, length]` causal mask built with integer comparisons: element `[i, j]` is
/// `i >= j`, true where query `i` may attend to key `j`.
pub fn causal_mask(length: usize) -> Result<Tensor, TensorError> {
    let positions = Tensor::arange(Arange::new(0i64, length as i64, 1))?;
    positions.unsqueeze(1)?.ge(&positions.unsqueeze(0)?)
}

/// `torch.nn.MultiheadAttention`: four [`Linear`] projections (query, key, value, output) and a
/// head count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MultiheadAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub heads: usize,
}

impl MultiheadAttention {
    /// Projections `[width, width]` with bias; `width` must be positive and divide evenly into
    /// a positive `heads`.
    pub fn new(
        builder: &mut Builder,
        name: &str,
        (width, heads): (usize, usize),
    ) -> Result<Self, ExampleError> {
        if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
            return Err(ExampleError::Check(format!(
                "width {width} is not a positive multiple of {heads} heads"
            )));
        }

        let shape = LinearShape {
            input: width,
            output: width,
            bias: true,
        };
        let mut projection = |part: &str| Linear::new(builder, &format!("{name}.{part}"), shape);

        Ok(Self {
            query: projection("query")?,
            key: projection("key")?,
            value: projection("value")?,
            output: projection("output")?,
            heads,
        })
    }

    /// Self-attention: `[batch, length, width] -> [batch, length, width]`.
    pub fn forward(
        &self,
        store: &Parameters,
        (input, mask): (&Tensor, AttentionMask<'_>),
    ) -> Result<Tensor, TensorError> {
        self.cross(store, (input, input, mask))
    }

    /// Queries from `queries` `[batch, q, width]`, keys and values from `context`
    /// `[batch, k, width]` (the lengths may differ): result `[batch, q, width]`.
    pub fn cross(
        &self,
        store: &Parameters,
        (queries, context, mask): (&Tensor, &Tensor, AttentionMask<'_>),
    ) -> Result<Tensor, TensorError> {
        let query = self.split_heads(&self.query.forward(store, queries)?)?;
        let key = self.split_heads(&self.key.forward(store, context)?)?;
        let value = self.split_heads(&self.value.forward(store, context)?)?;

        if query.shape()[0] != key.shape()[0] {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention queries and context need the same batch",
            ));
        }

        let (explicit, options) = match mask {
            AttentionMask::Full => (None, AttentionOptions::new()),
            AttentionMask::Causal => (None, AttentionOptions::new().with_causal(true)),
            AttentionMask::Explicit(mask) => (Some(mask), AttentionOptions::new()),
        };
        let heads = query.scaled_dot_product_attention_with(&key, &value, explicit, options)?;
        self.output.forward(store, &self.merge_heads(&heads)?)
    }

    /// `[batch, length, width] -> [batch, heads, length, width / heads]` (a view).
    fn split_heads(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        let shape = input.shape();

        if shape.len() != 3 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention expects rank 3",
            ));
        }

        input
            .reshape(&[shape[0], shape[1], self.heads, shape[2] / self.heads])?
            .transpose(1, 2)
    }

    /// `[batch, heads, length, head_width] -> [batch, length, width]`. The transposed view is
    /// not row-major, and `reshape` refuses to merge axes of a strided view, so this is one
    /// place where a copy (`contiguous`) is required.
    fn merge_heads(&self, heads: &Tensor) -> Result<Tensor, TensorError> {
        let shape = heads.shape();
        heads
            .transpose(1, 2)?
            .contiguous()?
            .reshape(&[shape[0], shape[2], shape[1] * shape[3]])
    }
}
