//! Backward-seed tensors decoded from the wire.

use crate::ValidationError;
use crate::contract::operation_error;
use crate::worker::EncodedTensor;

/// Backward seed for `outputs[0]`: complex outputs decode a complex seed, half
/// outputs and empty seeds take the output's dtype.
pub(in crate::worker) fn output_seed(
    outputs: &[train_station::Tensor],
    seed: &EncodedTensor,
) -> Result<train_station::Tensor, ValidationError> {
    let seed_tensor = if outputs[0].dtype().caps().complex {
        complex_seed(outputs, seed)?
    } else {
        tensor_from_encoded(seed)?
    };

    // An empty seed carries no width, so it takes the output's dtype (`abs` of C128 is F64).
    if matches!(outputs[0].dtype().name(), "f16" | "bf16") || seed.bytes().is_empty() {
        return seed_tensor
            .cast(outputs[0].dtype())
            .map_err(operation_error);
    }
    Ok(seed_tensor)
}

/// Complex seed tensor from the wire: little-endian real and imaginary halves
/// per element, `C64` at eight bytes and `C128` at sixteen.
fn complex_seed(
    outputs: &[train_station::Tensor],
    seed: &EncodedTensor,
) -> Result<train_station::Tensor, ValidationError> {
    let shape: Vec<_> = seed.shape().iter().map(|&dim| dim as usize).collect();

    if outputs[0].dtype().width() == 8 {
        let values = seed.bytes().as_chunks::<8>().0.iter().map(|bytes| {
            train_station::C64::new(
                f32::from_le_bytes(bytes[..4].try_into().unwrap()),
                f32::from_le_bytes(bytes[4..].try_into().unwrap()),
            )
        });
        train_station::Tensor::from_iter(values, &shape).map_err(operation_error)
    } else {
        let values = seed.bytes().as_chunks::<16>().0.iter().map(|bytes| {
            train_station::C128::new(
                f64::from_le_bytes(bytes[..8].try_into().unwrap()),
                f64::from_le_bytes(bytes[8..].try_into().unwrap()),
            )
        });
        train_station::Tensor::from_iter(values, &shape).map_err(operation_error)
    }
}

fn tensor_from_encoded(encoded: &EncodedTensor) -> Result<train_station::Tensor, ValidationError> {
    let shape: Vec<usize> = encoded
        .shape()
        .iter()
        .map(|dim| usize::try_from(*dim).unwrap_or(usize::MAX))
        .collect();
    let elements: usize = shape.iter().product();

    // The wire carries no dtype: eight bytes per element is an F64 seed.
    if elements > 0 && encoded.bytes().len() == elements * 8 {
        let values: Vec<f64> = encoded
            .bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| f64::from_le_bytes(*chunk))
            .collect();
        return train_station::Tensor::from_iter(values, &shape).map_err(operation_error);
    }

    let values: Vec<f32> = encoded
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    train_station::Tensor::from_iter(values, &shape).map_err(operation_error)
}
