//! Two-layer forward graph with externally seeded parameter and input VJPs.

use train_station::runtime::CPU_DEVICE;
use train_station::{F32_DTYPE, Tensor};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(super) const OPCODE: u32 = 28;

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    if words.len() != 2 || words.get(0)? != OPCODE || words.get(1)? != 1 {
        return Err(ValidationError::setup(
            "two-layer graph requires opcode 28 and revision 1",
        ));
    }
    let [first_weight, first_bias, second_weight, second_bias, input] = inputs else {
        return Err(ValidationError::setup(
            "two-layer graph requires two weight/bias pairs and one input",
        ));
    };
    if inputs.iter().any(|tensor| {
        tensor.dtype().identity() != F32_DTYPE.identity()
            || tensor.device().identity() != CPU_DEVICE
    }) || first_weight.rank() != 2
        || second_weight.rank() != 2
        || first_bias.rank() != 1
        || second_bias.rank() != 1
        || input.rank() != 2
    {
        return Err(ValidationError::setup(
            "two-layer graph requires F32 CPU matrix weights/input and vector biases",
        ));
    }

    input
        .linear(first_weight, Some(first_bias))
        .and_then(|hidden| hidden.relu())
        .and_then(|hidden| hidden.linear(second_weight, Some(second_bias)))
        .map_err(operation_error)
}

#[cfg(test)]
mod tests;
