use std::fmt::Debug;

pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element,
    ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    I128_DTYPE, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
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

pub fn is_host(dtype: &Dtype) -> bool {
    [
        &F32_DTYPE,
        &BOOL_DTYPE,
        &I64_DTYPE,
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &U16_DTYPE,
        &I32_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &I128_DTYPE,
        &U128_DTYPE,
    ]
    .iter()
    .any(|host| is(host, dtype))
}

pub fn kind<T>(result: Result<T, train_station::TensorError>) -> ErrorKind {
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

pub fn make(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn base(shape: &[usize], dtype: &Dtype) -> (Tensor, Vec<f32>) {
    let values = small(shape.iter().product(), is(dtype, &BOOL_DTYPE));
    (make(&values, shape, dtype), values)
}

/// `T` values of the F32 reference, built through the same cast.
pub fn expected<T: Element>(values: &[f32], shape: &[usize], dtype: &Dtype) -> Vec<T> {
    make(values, shape, dtype).to_vec::<T>().unwrap()
}

/// Logical values of `source` (row-major over `shape`) seen through `permutation`.
pub fn permuted(values: &[f32], shape: &[usize], permutation: &[usize]) -> Vec<f32> {
    let out: Vec<usize> = permutation.iter().map(|&dim| shape[dim]).collect();
    let total: usize = out.iter().product();
    let mut strides = vec![1; shape.len()];

    for dim in (0..shape.len().saturating_sub(1)).rev() {
        strides[dim] = strides[dim + 1] * shape[dim + 1];
    }

    (0..total)
        .map(|flat| {
            let mut rest = flat;
            let mut index = 0;
            for position in (0..out.len()).rev() {
                index += (rest % out[position]) * strides[permutation[position]];
                rest /= out[position];
            }
            values[index]
        })
        .collect()
}

pub fn assert_values<T: Element + PartialEq + Debug>(tensor: &Tensor, want: &[T], label: &str) {
    assert_eq!(tensor.to_vec::<T>().unwrap(), want, "{label}");
}

pub fn address<T: Element>(tensor: &Tensor) -> usize {
    tensor.host_read::<T>().unwrap().as_slice().as_ptr() as usize
}
