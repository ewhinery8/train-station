//! Frozen public-operation controls. Optimized experiment variants remain unselected.

use train_station::runtime::CPU_DEVICE;
use train_station::{Bool, F32_DTYPE, Tensor};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

mod prepared;
pub(crate) use prepared::PreparedPractical;

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    validate_inputs(inputs)?;
    match words.get(0)? {
        31 => epilogue(inputs, words),
        32 | 33 => {
            let mut owner = PreparedPractical::new(inputs, words)?;
            owner.invoke(true)?;
            owner.observe()
        }
        34 => attributes(inputs, words),
        _ => Err(ValidationError::setup("unknown practical recipe")),
    }
}

pub(super) fn validate_inputs(inputs: &[Tensor]) -> Result<(), ValidationError> {
    if inputs.iter().any(|input| {
        input.dtype().identity() != F32_DTYPE.identity() || input.device().identity() != CPU_DEVICE
    }) {
        return Err(ValidationError::setup(
            "practical recipe requires F32 CPU inputs",
        ));
    }
    Ok(())
}

fn epilogue(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    if words.len() != 2 || words.get(1)? != 1 {
        return Err(ValidationError::setup("epilogue requires revision 1"));
    }

    let [input, weight, bias] = inputs else {
        return Err(ValidationError::setup(
            "epilogue requires input, weight and bias",
        ));
    };

    if !matches!(input.shape(), [1, 64] | [256, 64])
        || weight.shape() != [64, 64]
        || bias.shape() != [64]
    {
        return Err(ValidationError::setup(
            "epilogue geometry differs from frozen definition",
        ));
    }

    let _guard = train_station::no_grad();
    crate::experiment::epilogue::apply(input, weight, bias).map_err(operation_error)
}

fn attributes(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    if words.len() != 3 || words.get(1)? != 1 || words.get(2)? > 4 {
        return Err(ValidationError::setup(
            "inline attributes require revision 1 and mode 0..4",
        ));
    }

    let mode = words.get(2)?;
    let expected = if mode == 1 {
        3
    } else if matches!(mode, 3 | 4) {
        2
    } else {
        1
    };

    if inputs.len() != expected {
        return Err(ValidationError::setup(
            "inline attribute operand count differs",
        ));
    }

    let input = &inputs[0];
    let shape = input.shape();
    if !matches!(shape, [4, 7] | [16] | [256, 1024]) || (mode <= 1 && input.rank() != 2) {
        return Err(ValidationError::setup(
            "inline attribute geometry differs from frozen definition",
        ));
    }

    let _guard = train_station::no_grad();
    match mode {
        0 => input.softmax(1).map_err(operation_error),
        1 => input
            .layer_norm_eps(&shape[1..], Some(&inputs[1]), Some(&inputs[2]), 1e-5)
            .map_err(operation_error),
        2 => input.add_scalar(0.25).map_err(operation_error),
        3 => {
            let mask = Tensor::from_iter(
                (0..input.numel()).map(|index| Bool::from_bool(index % 3 == 0)),
                shape,
            )
            .map_err(operation_error)?;
            input.where_cond(&mask, &inputs[1]).map_err(operation_error)
        }
        4 => input.add(&inputs[1]).map_err(operation_error),
        _ => unreachable!("mode admitted"),
    }
}

#[cfg(test)]
mod tests;
