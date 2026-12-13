//! The in-projections and the head views of their results.

use std::rc::Rc;

use super::{InProjection, MultiHeadAttention, Projection};
use crate::{ErrorKind, Tensor, TensorError};

/// Head-split operands of the kernel: `[B, H, L, D]`, `[B, Hkv, S, D]`, `[B, Hkv, S, D]`.
pub(super) struct Operands {
    pub(super) query: Tensor,
    pub(super) key: Tensor,
    pub(super) value: Tensor,
}

/// Whether two handles name one value, so one product serves both.
fn same(left: &Tensor, right: &Tensor) -> bool {
    Rc::ptr_eq(left.value(), right.value())
}

/// An unbatched `[L, E]` operand as `[1, L, E]`; a batched one as it is.
pub(super) fn batched(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.rank() == 2 {
        tensor.unsqueeze(0)
    } else {
        Ok(tensor.clone())
    }
}

/// `output` without the batch axis an unbatched operand was given.
pub(super) fn lowered(output: Tensor, unbatched: bool) -> Result<Tensor, TensorError> {
    if unbatched {
        output.squeeze(Some(0))
    } else {
        Ok(output)
    }
}

/// The keys and the values batched: one handle when they are one tensor, so one product
/// serves both.
pub(super) fn memory(memory: (&Tensor, &Tensor)) -> Result<(Tensor, Tensor), TensorError> {
    if memory.0.rank() != memory.1.rank() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "the query, the keys and the values are all batched or all unbatched",
        ));
    }

    let key = batched(memory.0)?;
    let value = if same(memory.0, memory.1) {
        key.clone()
    } else {
        batched(memory.1)?
    };
    Ok((key, value))
}

/// `[B, L, E]` operands only.
pub(super) fn sequence(tensor: &Tensor) -> Result<[usize; 3], TensorError> {
    <[usize; 3]>::try_from(tensor.shape()).map_err(|_| {
        TensorError::new(
            ErrorKind::Shape,
            "multi-head attention takes [L, E] or batch-first [B, L, E] operands",
        )
    })
}

/// A projection's result `[B, L, parts · heads · D]` as `parts` views `[B, heads, L, D]`.
pub(super) fn heads(
    projected: &Tensor,
    parts: usize,
    split: (usize, usize),
) -> Result<Vec<Tensor>, TensorError> {
    let [batch, length, width] = sequence(projected)?;
    let (heads, depth) = split;
    if width != parts * heads * depth {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "a projection weight does not produce the head count times the head width",
        ));
    }
    if parts == 1 {
        let split = projected.reshape(&[batch, length, heads, depth])?;
        return Ok(vec![split.transpose(1, 2)?]);
    }

    let split = projected.reshape(&[batch, length, parts, heads, depth])?;
    (0..parts)
        .map(|part| {
            split
                .narrow(2, part as i64, 1)?
                .squeeze(Some(2))?
                .transpose(1, 2)
        })
        .collect()
}

/// `input` `[B, L, K]` through `weight` `[N, K]` and an optional bias `[N]`: `[B, L, N]`.
///
/// One row is the matrix-vector product `W x`; more are `X Wᵀ` on the transposed view of
/// the weight. Both are [`Tensor::matmul`], whose gradients are two products.
fn projected(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    let [batch, length, width] = sequence(input)?;
    if weight.rank() != 2 || weight.shape()[1] != width {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "a projection weight is [outputs, inputs] over the width of its operand",
        ));
    }

    let rows = batch * length;
    let flat = input.contiguous()?;
    let product = if rows == 1 {
        weight.matmul(&flat.reshape(&[width])?)?
    } else {
        flat.reshape(&[rows, width])?
            .matmul(&weight.transpose(0, 1)?)?
    };
    let product = match bias {
        Some(bias) => product.add(bias)?,
        None => product,
    };

    product.reshape(&[batch, length, weight.shape()[0]])
}

impl Projection<'_> {
    /// `input` through the projection.
    pub(super) fn apply(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        projected(input, self.weight, self.bias)
    }

    /// `input` through `count` runs of `width` rows of a packed projection, from run
    /// `first`.
    pub(super) fn rows(
        &self,
        input: &Tensor,
        runs: (usize, usize, usize),
    ) -> Result<Tensor, TensorError> {
        let (first, count, width) = runs;
        if self.weight.shape().first() != Some(&(3 * width)) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "a packed in-projection weight is [3E, E]",
            ));
        }
        if count == 3 {
            return self.apply(input);
        }

        let (start, length) = ((first * width) as i64, count * width);
        let weight = self.weight.narrow(0, start, length)?;
        let bias = self
            .bias
            .map(|bias| bias.narrow(0, start, length))
            .transpose()?;
        projected(input, &weight, bias.as_ref())
    }
}

impl MultiHeadAttention<'_> {
    /// The query width `E` the output projection merges the heads to, and the head
    /// width `D`.
    pub(super) fn widths(&self) -> Result<(usize, usize), TensorError> {
        let width = self.output.weight.shape().last().copied().unwrap_or(0);
        Ok((width, self.depth(width)?))
    }

    /// The projected query `[B, L, E]` as `[B, H, L, D]`.
    pub(super) fn query_heads(&self, query: &Tensor) -> Result<Tensor, TensorError> {
        let (width, depth) = self.widths()?;
        let projected = match self.input {
            InProjection::Packed(packed) => packed.rows(query, (0, 1, width))?,
            InProjection::Separate { query: first, .. } => first.apply(query)?,
        };
        let mut parts = heads(&projected, 1, (self.heads, depth))?;
        Ok(parts.pop().expect("one part"))
    }

    /// The projected keys and values as `[B, Hkv, S, D]` each: one product when a packed
    /// projection reads both from one tensor.
    pub(super) fn memory_heads(
        &self,
        memory: (&Tensor, &Tensor),
    ) -> Result<(Tensor, Tensor), TensorError> {
        let (key, value) = memory;
        let (width, depth) = self.widths()?;
        if sequence(key)?[..2] != sequence(value)?[..2] {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "keys and values share the batch and the length",
            ));
        }

        let split = (self.key_value_heads, depth);
        let mut parts = match self.input {
            InProjection::Packed(packed) if same(key, value) => {
                heads(&packed.rows(key, (1, 2, width))?, 2, split)?
            }
            InProjection::Packed(packed) => {
                let mut parts = heads(&packed.rows(key, (1, 1, width))?, 1, split)?;
                parts.extend(heads(&packed.rows(value, (2, 1, width))?, 1, split)?);
                parts
            }
            InProjection::Separate {
                key: second,
                value: third,
                ..
            } => {
                let mut parts = heads(&second.apply(key)?, 1, split)?;
                parts.extend(heads(&third.apply(value)?, 1, split)?);
                parts
            }
        };

        let value = parts.pop().expect("two parts");
        let key = parts.pop().expect("two parts");
        Ok((key, value))
    }

    /// Projects the operands and splits their heads, with as few products as the
    /// projections and the operands' identities allow.
    pub(super) fn operands(
        &self,
        query: &Tensor,
        memory: (&Tensor, &Tensor),
    ) -> Result<Operands, TensorError> {
        let (width, depth) = self.widths()?;
        let (key, value) = self::memory(memory)?;
        let query = if same(query, memory.0) {
            key.clone()
        } else {
            batched(query)?
        };
        if query.rank() != key.rank() || sequence(&query)?[0] != sequence(&key)?[0] {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "queries and keys share the batch, or are all unbatched",
            ));
        }

        if let InProjection::Packed(packed) = self.input
            && same(&query, &key)
            && same(&key, &value)
        {
            let mut parts = heads(&packed.rows(&query, (0, 3, width))?, 3, (self.heads, depth))?;
            let value = parts.pop().expect("three parts");
            let key = parts.pop().expect("three parts");
            let query = parts.pop().expect("three parts");
            return Ok(Operands { query, key, value });
        }

        let query = self.query_heads(&query)?;
        let (key, value) = self.memory_heads((&key, &value))?;
        Ok(Operands { query, key, value })
    }
}
