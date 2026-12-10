//! Scalar chain. Observation and graph retirement belong to the worker invocation.

use train_station::{F32_DTYPE, Tensor};

use crate::ValidationError;
use crate::contract::GraphWords;
use crate::contract::operation_error;

pub(super) const OPCODE: u32 = 24;

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    if !matches!(words.len(), 3 | 4)
        || words.get(1)? != 1
        || !matches!(words.get(2)?, 1 | 16 | 64)
        || words.len() == 4 && words.get(3)? > 1
    {
        return Err(ValidationError::setup(
            "scalar chain requires opcode 24, revision 1 and length 1, 16 or 64",
        ));
    }
    let [input] = inputs else {
        return Err(ValidationError::setup(
            "scalar chain requires one F32 input",
        ));
    };
    if input.dtype().identity() != F32_DTYPE.identity() || !matches!(input.shape(), [16] | [65536])
    {
        return Err(ValidationError::setup(
            "scalar chain requires a rank-one F32 input of length 16 or 65536",
        ));
    }

    let mut output = input.clone();
    for stage in 0..words.get(2)? {
        output = if stage % 2 == 0 {
            output.add_scalar(1.0 / 64.0)
        } else {
            output.mul_scalar(63.0 / 64.0)
        }
        .map_err(operation_error)?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
