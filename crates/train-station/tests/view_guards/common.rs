pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, IndexSpec, SliceRange,
    Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE, Unfold, no_grad,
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
pub const NON_F32_DIFFERENTIABLE: [&Dtype; 5] =
    [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE, &C128_DTYPE];

pub fn same(left: &Dtype, right: &Dtype) -> bool {
    left.identity() == right.identity()
}

pub fn kind<T>(result: Result<T, TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

/// Small exact values (below 100); Bool alternates.
pub fn small(count: usize, dtype: &Dtype) -> Vec<f32> {
    (0..count)
        .map(|at| {
            let value = (at * 7 + 3) % 100;
            if same(dtype, &BOOL_DTYPE) {
                (value % 2) as f32
            } else {
                value as f32
            }
        })
        .collect()
}

pub fn make(shape: &[usize], dtype: &Dtype) -> Tensor {
    let count = shape.iter().product();
    Tensor::from_iter(small(count, dtype), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn tracked(shape: &[usize], dtype: &Dtype) -> Tensor {
    make(shape, dtype).requires_grad(true).unwrap()
}

pub fn reverse(axis_count: usize) -> Vec<IndexSpec> {
    (0..axis_count)
        .map(|_| IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        })
        .collect()
}

pub fn range(start: usize, end: usize) -> SliceRange {
    SliceRange::new(start, end)
}
