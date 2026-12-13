//! Cached decoding: a self-attention step over the positions decoded so far, and
//! cross-attention steps over a memory projected once.

use super::cache::{KeyValueCache, Rows};
use super::project::{Operands, batched, heads, lowered, memory, sequence};
use super::{InProjection, MultiHeadAttention};
use crate::{ErrorKind, F64_DTYPE, Tensor, TensorError, no_grad};

/// Appends the key and value rows of `projected` host tensors, `(tensor, first column)`
/// each, for `count` positions.
fn appended(
    cache: &mut KeyValueCache,
    projected: [(&Tensor, usize); 2],
    count: usize,
) -> Result<(), TensorError> {
    let [(keys, first_key), (values, first_value)] = projected;
    let stride = |tensor: &Tensor| tensor.shape().last().copied().unwrap_or(0);
    let [_, heads, _, depth] = cache.shape();
    let whole = if first_key == 0 { 1 } else { 3 };
    if stride(keys) != whole * heads * depth || stride(values) != stride(keys) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "a projection weight does not produce the head count times the head width",
        ));
    }

    macro_rules! typed {
        ($element:ty) => {{
            let (keys_host, values_host) = (
                keys.host_read::<$element>()?,
                values.host_read::<$element>()?,
            );
            let rows = |data, tensor, first| Rows {
                data,
                stride: stride(tensor),
                first,
            };
            cache.extend(
                (
                    rows(keys_host.as_slice(), keys, first_key),
                    rows(values_host.as_slice(), values, first_value),
                ),
                count,
            )
        }};
    }

    if keys.dtype().identity() == F64_DTYPE.identity() {
        typed!(f64)
    } else {
        typed!(f32)
    }
}

impl MultiHeadAttention<'_> {
    /// One step of cached self-attention: projects the `T` new `tokens` `[B, T, E]`,
    /// appends their keys and values to `cache` and attends the new queries over
    /// everything cached, `[B, T, E]`.
    ///
    /// The step equals the same rows of the causal [`Self::self_attention`] over the
    /// whole sequence: the kernel never reads a key after a query, so its part is
    /// identical bit for bit on identical projected operands, and the projections agree
    /// to rounding (one row is a matrix-vector product, more are a matrix product). The
    /// causal option is implied; an attention mask is read at the rows of the new
    /// positions and a key mask over the cached keys.
    ///
    /// Decoding is inference: the step records no gradient, and its result is computed
    /// before the call returns, so the next step appends in place.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for tokens, weights or masks that do not fit, a cache of
    /// other heads or another batch, or a full cache; otherwise the errors of the
    /// composed operations.
    pub fn decode_step(
        &self,
        tokens: &Tensor,
        cache: &mut KeyValueCache,
    ) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        let lifted = batched(tokens)?;
        let [batch, count, _] = sequence(&lifted)?;
        let (width, depth) = self.widths()?;
        let [held, groups, _, lanes] = cache.shape();
        if (held, groups, lanes) != (batch, self.key_value_heads, depth) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the cache holds [B, key/value heads, capacity, head width] of this layer",
            ));
        }

        let first = cache.len();
        let query = match self.input {
            InProjection::Packed(packed) => {
                let projected = packed.rows(&lifted, (0, 3, width))?;
                appended(cache, [(&projected, width), (&projected, 2 * width)], count)?;
                heads(&projected, 3, (self.heads, depth))?.swap_remove(0)
            }
            InProjection::Separate { key, value, .. } => {
                let (keys, values) = (key.apply(&lifted)?, value.apply(&lifted)?);
                appended(cache, [(&keys, 0), (&values, 0)], count)?;
                self.query_heads(&lifted)?
            }
        };

        let operands = Operands {
            query,
            key: cache.keys()?,
            value: cache.values()?,
        };
        let mask = self.step_mask((first, count), cache.len())?;
        let output = self.attend(&operands, (mask.as_ref(), false))?;
        output.eval()?;
        lowered(output, tokens.rank() == 2)
    }

    /// Projects the `memory` of cross-attention, its keys `[B, S, Ek]` and values
    /// `[B, S, Ev]`, once into a full cache for [`Self::cross_step`]. The cache is
    /// detached from gradient recording.
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    pub fn memory_cache(&self, memory: (&Tensor, &Tensor)) -> Result<KeyValueCache, TensorError> {
        let _guard = no_grad();
        let (key, value) = self::memory(memory)?;
        let (keys, values) = self.memory_heads((&key, &value))?;
        KeyValueCache::from_heads(&keys, &values)
    }

    /// Cross-attention of `query` `[B, T, E]` over a memory cached by
    /// [`Self::memory_cache`]: only the query is projected. The masks are read as given,
    /// over every cached key; the causal option does not apply. Like every cached entry
    /// it records no gradient.
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    pub fn cross_step(&self, query: &Tensor, cache: &KeyValueCache) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        let [batch, groups, _, lanes] = cache.shape();
        let lifted = batched(query)?;
        let (_, depth) = self.widths()?;
        if (sequence(&lifted)?[0], groups, lanes) != (batch, self.key_value_heads, depth) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the cache holds [B, key/value heads, capacity, head width] of this layer",
            ));
        }

        let operands = Operands {
            query: self.query_heads(&lifted)?,
            key: cache.keys()?,
            value: cache.values()?,
        };
        let mask = self.combined(self.mask, self.key_rows(cache.len(), true)?)?;
        let output = self.attend(&operands, (mask.as_ref(), false))?;
        lowered(output, query.rank() == 2)
    }
}
