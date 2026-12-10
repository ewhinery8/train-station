pub use train_station::{ErrorKind, I32_DTYPE, Tensor, TensorError, no_grad};

/// A tracked f32 vector leaf.
pub fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub fn plain(values: &[f32]) -> Tensor {
    Tensor::from_slice(values).unwrap()
}

pub fn ints(values: &[i32]) -> Tensor {
    Tensor::from_slice(values).unwrap()
}

/// F32 values as bit patterns, so NaN and signed zero compare exactly.
pub fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

pub fn gradient_bits(tensor: &Tensor) -> Option<Vec<u32>> {
    tensor.grad().map(|gradient| bits(&gradient))
}

pub fn kind<T>(result: Result<T, TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}
