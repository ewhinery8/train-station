pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BackwardOptions, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, GradientOptions, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE,
    Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE, enable_grad,
    no_grad,
};

pub const ALL: [&Dtype; 17] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
    &BOOL_DTYPE,
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
];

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

pub fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

pub fn gradient(tensor: &Tensor) -> Vec<f32> {
    values(&tensor.grad().expect("a published gradient"))
}

pub fn kind<T>(result: Result<T, TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

pub fn retain() -> BackwardOptions {
    BackwardOptions::new().with_retain(true)
}

pub fn seeded(seed: Tensor) -> BackwardOptions {
    BackwardOptions::new().with_seed(seed).with_retain(false)
}

pub fn same(left: &Dtype, right: &Dtype) -> bool {
    left.identity() == right.identity()
}
