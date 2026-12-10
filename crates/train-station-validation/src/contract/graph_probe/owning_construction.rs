//! Frozen owning import and constructor calls; the invocation owns and retires its output.

use train_station::{F32_DTYPE, Tensor, TensorBuilder};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(super) const OPCODE: u32 = 27;

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    if words.len() != 4 || words.get(1)? != 1 || words.get(2)? > 4 {
        return Err(ValidationError::setup(
            "owning construction requires revision, mode and count",
        ));
    }

    let count = words.get(3)? as usize;
    if !matches!(count, 0 | 1 | 16 | 8192 | 9_625_000 | 38_500_000) {
        return Err(ValidationError::setup(
            "owning construction count is outside the frozen controls",
        ));
    }

    let mode = words.get(2)?;
    if matches!(mode, 0 | 4) {
        let [input] = inputs else {
            return Err(ValidationError::setup(
                "owning import requires one immutable source",
            ));
        };

        if input.shape() != [count]
            || input.dtype().identity() != F32_DTYPE.identity()
            || !input.layout().is_contiguous()
        {
            return Err(ValidationError::setup(
                "owning import requires the packed F32 source count",
            ));
        }

        let source = input.host_read::<f32>().map_err(operation_error)?;
        return if mode == 0 {
            Tensor::from_slice(source.as_ref()).map_err(operation_error)
        } else {
            let runtime = train_station::default_runtime().map_err(operation_error)?;
            let mut builder =
                TensorBuilder::<f32>::try_new(&runtime, &[count]).map_err(operation_error)?;
            builder.extend(source.as_ref()).map_err(operation_error)?;
            builder.finish().map_err(operation_error)
        };
    }

    if !inputs.is_empty() {
        return Err(ValidationError::setup(
            "constructor fill takes no source tensors",
        ));
    }

    match mode {
        1 => Tensor::zeros(&[count]),
        2 => Tensor::ones(&[count]),
        3 => Tensor::full(&[count], 0.25),
        _ => unreachable!("mode was admitted"),
    }
    .map_err(operation_error)
}

#[cfg(test)]
mod tests;
