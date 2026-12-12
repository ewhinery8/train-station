//! High-precision composition for the F64 and half dtype cells. Half saves and adjoints
//! stay in F32 until the final output or leaf-gradient conversion.

use crate::operation::shape::attention_shape_buffer;
use crate::ops::scaled_dot_product_attention::AttentionOptions;
use crate::ops::scaled_dot_product_attention::scores::{MaskScores, SafeSoftmax};
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::small::Small;
use crate::{BOOL_DTYPE, CPU_DEVICE, Dtype, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor, TensorError};

pub(in crate::ops::scaled_dot_product_attention) fn attention(
    query: &Tensor,
    (key, value, mask): (&Tensor, &Tensor, Option<&Tensor>),
    options: AttentionOptions,
) -> Result<Tensor, TensorError> {
    let shape = validate(query, (key, value, mask), options)?;
    let dtype = query.dtype();
    let accumulator = if dtype.identity() == F64_DTYPE.identity() {
        &F64_DTYPE
    } else {
        &F32_DTYPE
    };
    let query = query.cast(accumulator)?;
    let key = key.cast(accumulator)?;
    let value = value.cast(accumulator)?;

    if value.numel() == 0 || query.shape()[query.rank() - 2] == 0 {
        // The empty boundary has no mask edge. Keep the same zero dependency on
        // all three operands, including nonfinite values and signed seed sums.
        let zero = scalar(&query, accumulator, 0.0)?;
        let total = query
            .sum()?
            .add(&key.sum()?)?
            .add(&value.sum()?)?
            .mul(&zero)?;
        return total.expand(shape.as_slice())?.contiguous()?.cast(dtype);
    }

    let depth = query.shape()[query.rank() - 1];
    let scale = options
        .scale()
        .unwrap_or_else(|| 1.0 / (depth as f64).sqrt());
    let magnitude = if scale < 0.0 { -scale } else { scale };
    let factor = magnitude.sqrt();
    let key_factor = scalar(&query, accumulator, factor)?;
    let query_factor = if scale < 0.0 {
        scalar(&query, accumulator, -factor)?
    } else {
        key_factor.clone()
    };

    let query = query.mul(&query_factor)?;
    let key = key.mul(&key_factor)?.transpose(-1, -2)?;
    let mut scores = crate::ops::scaled_dot_product_attention::grouped::product(
        &query,
        &key,
        options.enable_gqa(),
    )?;

    if let Some(mask) = mask {
        scores = if mask.dtype().identity() == BOOL_DTYPE.identity() {
            scores.apply_inputs(MaskScores(false), &[mask])?
        } else {
            scores.add(&mask.cast(accumulator)?)?
        };
    } else if options.causal() {
        scores = scores.apply(MaskScores(true))?;
    }

    let probabilities = scores.apply(SafeSoftmax)?;
    let probabilities = if options.dropout_p() > 0.0 {
        crate::ops::scaled_dot_product_attention::dropout::apply(&probabilities, options)?
    } else {
        probabilities
    };

    crate::ops::scaled_dot_product_attention::value_product::product(
        &probabilities,
        &value,
        options.enable_gqa(),
    )?
    .cast(dtype)
}

pub(in crate::ops::scaled_dot_product_attention) fn scalar(
    source: &Tensor,
    dtype: &Dtype,
    value: f64,
) -> Result<Tensor, TensorError> {
    source.value().runtime().enter(|| {
        if dtype.identity() == F64_DTYPE.identity() {
            Tensor::scalar(value)
        } else {
            Tensor::scalar(value as f32)
        }
    })
}

fn validate(
    query: &Tensor,
    (key, value, mask): (&Tensor, &Tensor, Option<&Tensor>),
    options: AttentionOptions,
) -> Result<Small<usize, 8>, TensorError> {
    let runtime = query.value().runtime();
    let operands = [Some(query), Some(key), Some(value), mask];

    if operands
        .iter()
        .flatten()
        .any(|tensor| !runtime.same_owner(tensor.value().runtime()))
    {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "attention operands use different runtimes; create them inside the same `runtime.enter(|| ...)` call",
        ));
    }

    if real_float_dtype(query.dtype().identity()).is_none()
        || [key, value]
            .iter()
            .any(|tensor| tensor.dtype() != query.dtype())
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "attention requires one real floating dtype for query, key and value",
        ));
    }

    if operands
        .iter()
        .flatten()
        .any(|tensor| tensor.device().identity() != CPU_DEVICE)
    {
        return Err(TensorError::new(
            ErrorKind::Device,
            "attention requires CPU operands",
        ));
    }

    if [query, key, value].iter().any(|tensor| tensor.rank() < 2) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "attention query, key and value require rank at least two",
        ));
    }

    if let Some(mask) = mask {
        if options.causal() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention mask and causal mode are mutually exclusive",
            ));
        }

        if mask.dtype() != query.dtype()
            && mask.dtype() != &F32_DTYPE
            && mask.dtype() != &BOOL_DTYPE
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "attention mask must be Boolean, F32 or the query dtype",
            ));
        }
    }

    attention_shape_buffer(
        (query.shape(), key.shape(), value.shape()),
        mask.map(Tensor::shape),
        options.enable_gqa(),
    )
}
