pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element,
    ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
    enable_grad, no_grad,
};

/// Calls `$check::<T>(&DTYPE)` for each of the 17 dtypes with its native element type.
#[macro_export]
macro_rules! each_dtype {
    ($check:ident) => {{
        $check::<f32>(&F32_DTYPE);
        $check::<f64>(&F64_DTYPE);
        $check::<F16>(&F16_DTYPE);
        $check::<Bf16>(&BF16_DTYPE);
        $check::<C64>(&C64_DTYPE);
        $check::<C128>(&C128_DTYPE);
        $check::<Bool>(&BOOL_DTYPE);
        $check::<i8>(&I8_DTYPE);
        $check::<i16>(&I16_DTYPE);
        $check::<i32>(&I32_DTYPE);
        $check::<i64>(&I64_DTYPE);
        $check::<i128>(&I128_DTYPE);
        $check::<u8>(&U8_DTYPE);
        $check::<u16>(&U16_DTYPE);
        $check::<u32>(&U32_DTYPE);
        $check::<u64>(&U64_DTYPE);
        $check::<u128>(&U128_DTYPE);
    }};
}

pub fn is(dtype: &Dtype, other: &Dtype) -> bool {
    dtype.identity() == other.identity()
}

pub fn kind<T>(result: Result<T, TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

/// Values below 100, exact in every dtype; Bool alternates.
pub fn small(count: usize, boolean: bool) -> Vec<f32> {
    (0..count)
        .map(|at| {
            let value = (at * 7 + 3) % 100;
            if boolean {
                (value % 2) as f32
            } else {
                value as f32
            }
        })
        .collect()
}

pub fn base(shape: &[usize], dtype: &Dtype) -> Tensor {
    let values = small(shape.iter().product(), is(dtype, &BOOL_DTYPE));
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn plain(values: &[f32]) -> Tensor {
    Tensor::from_slice(values).unwrap()
}

pub fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}
