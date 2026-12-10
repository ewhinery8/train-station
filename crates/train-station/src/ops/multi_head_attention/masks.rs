//! The one mask operand the kernel reads: the attention mask and the key mask composed
//! at their broadcast shape, never at `[B, H, L, S]` unless the attention mask has it.

use super::MultiHeadAttention;
use super::project::Operands;
use crate::{Arange, BOOL_DTYPE, ErrorKind, F32_DTYPE, Tensor, TensorError};

fn boolean(mask: &Tensor) -> bool {
    mask.dtype().identity() == BOOL_DTYPE.identity()
}

/// `mask` with every pair `keep` clears excluded: a Boolean mask stays Boolean, a float
/// mask takes negative infinity there, which the kernel reads as an exclusion.
pub(super) fn kept(mask: &Tensor, keep: &Tensor) -> Result<Tensor, TensorError> {
    if boolean(mask) {
        mask.logical_and(keep)
    } else {
        mask.masked_fill(&keep.logical_not()?, f32::NEG_INFINITY)
    }
}

/// Rows `first..first + count` and keys `..keys` of a mask over `[.., L, S]`; an axis of
/// one stays broadcast.
fn window(mask: &Tensor, rows: (usize, usize), keys: usize) -> Result<Tensor, TensorError> {
    let rank = mask.rank();
    let mut window = mask.clone();
    if rank >= 2 && mask.shape()[rank - 2] != 1 {
        window = window.narrow(rank as isize - 2, rows.0 as i64, rows.1)?;
    }
    if rank >= 1 && mask.shape()[rank - 1] != 1 {
        window = window.narrow(rank as isize - 1, 0, keys)?;
    }

    Ok(window)
}

/// Boolean `[count, keys]`: key `s` takes part in the query at position `first + l` when
/// `s <= first + l`.
fn causal(rows: (usize, usize), keys: usize) -> Result<Tensor, TensorError> {
    let (first, count) = rows;
    let positions = Tensor::arange(Arange::new(first as i64, (first + count) as i64, 1))?;
    let keys = Tensor::arange(Arange::new(0i64, keys as i64, 1))?;
    keys.unsqueeze(0)?.le(&positions.unsqueeze(1)?)
}

impl MultiHeadAttention<'_> {
    /// The key mask's first `keys` columns as a `[B, 1, 1, keys]` view. `exact` refuses a
    /// mask over more keys.
    pub(super) fn key_rows(&self, keys: usize, exact: bool) -> Result<Option<Tensor>, TensorError> {
        let Some(mask) = self.key_mask else {
            return Ok(None);
        };
        let lifted;
        let mask = if mask.rank() == 1 {
            lifted = mask.unsqueeze(0)?;
            &lifted
        } else {
            mask
        };
        let fits = mask.rank() == 2
            && boolean(mask)
            && if exact {
                mask.shape()[1] == keys
            } else {
                mask.shape()[1] >= keys
            };
        if !fits {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the key mask is Boolean [B, S] or [S] over the keys",
            ));
        }

        mask.narrow(1, 0, keys)?
            .unsqueeze(1)?
            .unsqueeze(1)
            .map(Some)
    }

    /// The attention mask and the key mask as one operand.
    pub(super) fn combined(
        &self,
        mask: Option<&Tensor>,
        keys: Option<Tensor>,
    ) -> Result<Option<Tensor>, TensorError> {
        match (mask, keys) {
            (None, keys) => Ok(keys),
            (Some(mask), None) => Ok(Some(mask.clone())),
            (Some(mask), Some(keys)) => kept(mask, &keys).map(Some),
        }
    }

    /// The mask operand and the causal flag of a whole forward. The fused F32 kernel
    /// composes the flag with a mask; the other dtypes' composed path takes the rule
    /// inside the mask.
    pub(super) fn forward_mask(
        &self,
        operands: &Operands,
    ) -> Result<(Option<Tensor>, bool), TensorError> {
        let (rows, keys) = (operands.query.shape()[2], operands.key.shape()[2]);
        let mask = self.combined(self.mask, self.key_rows(keys, true)?)?;
        let fused = operands.query.dtype().identity() == F32_DTYPE.identity();
        match mask {
            Some(mask) if self.causal && !fused => {
                Ok((Some(kept(&mask, &causal((0, rows), keys)?)?), false))
            }
            mask => Ok((mask, self.causal)),
        }
    }

    /// The mask of a decoding step whose `rows.1` queries sit at positions `rows.0..`
    /// over the first `keys` cached keys. One query needs no causal rule: every cached
    /// key is at or before it.
    pub(super) fn step_mask(
        &self,
        rows: (usize, usize),
        keys: usize,
    ) -> Result<Option<Tensor>, TensorError> {
        let mut mask = self.mask.map(|mask| window(mask, rows, keys)).transpose()?;
        if rows.1 > 1 {
            let causal = causal(rows, keys)?;
            mask = Some(match mask {
                Some(mask) => kept(&mask, &causal)?,
                None => causal,
            });
        }

        self.combined(mask.as_ref(), self.key_rows(keys, false)?)
    }
}
