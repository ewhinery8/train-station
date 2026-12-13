//! The dropout recipe's explicit F32 uniform stream, with accumulator-precision scales.

use crate::ops::scaled_dot_product_attention::AttentionOptions;
use crate::ops::scaled_dot_product_attention::kernels::dtyped::scalar;
use crate::{Distribution, F64_DTYPE, Tensor, TensorError};

pub(super) fn apply(input: &Tensor, options: AttentionOptions) -> Result<Tensor, TensorError> {
    let probability = options.dropout_p();
    if probability == 0.0 {
        return Ok(input.clone());
    }

    options.generator().advance(input.numel() as u64)?;
    input.value().runtime().enter(|| {
        if probability == 1.0 {
            return input.mul(&scalar(input, input.dtype(), 0.0)?);
        }

        let draws = Tensor::uniform(
            input.shape(),
            options.generator(),
            Distribution {
                loc: 0.0,
                scale: 1.0,
            },
        )?;

        // A representable F32 probability needs no widened draw buffer. For an
        // arbitrary F64 threshold, compare the exact F32 draws in F64 instead.
        let keep = if f64::from(probability as f32) == probability {
            draws.ge(&Tensor::scalar(probability as f32)?)?
        } else {
            draws.cast(&F64_DTYPE)?.ge(&Tensor::scalar(probability)?)?
        };

        let keep =
            keep.cast(input.dtype())?
                .div(&scalar(input, input.dtype(), 1.0 - probability)?)?;

        // Mul saves this immutable scale tensor for every retained/requested VJP.
        input.mul(&keep)
    })
}
