pub use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bool, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, U8_DTYPE, U16_DTYPE,
    U32_DTYPE, U64_DTYPE, U128_DTYPE,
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

pub fn kind<T>(result: Result<T, train_station::TensorError>) -> ErrorKind {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.kind(),
    }
}

pub fn is(dtype: &Dtype, other: &Dtype) -> bool {
    dtype.identity() == other.identity()
}

/// Values below 100 so every host dtype holds them exactly; Bool alternates.
pub fn small(seed: usize, count: usize, boolean: bool) -> Vec<f32> {
    (0..count)
        .map(|at| {
            let value = (seed * 37 + at * 3 + 1) % 100;

            if boolean {
                (value % 2) as f32
            } else {
                value as f32
            }
        })
        .collect()
}

pub fn typed(seed: usize, shape: &[usize], dtype: &Dtype) -> Tensor {
    let count = shape.iter().product();
    Tensor::from_iter(small(seed, count, is(dtype, &BOOL_DTYPE)), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub fn as_f32(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

pub fn floats(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    floats(values, shape).requires_grad(true).unwrap()
}

/// A Bool tensor from bytes 0 or 1 (the constructor refuses any other byte).
pub fn mask(bytes: &[u8], shape: &[usize]) -> Tensor {
    Tensor::from_iter(bytes.iter().map(|&byte| Bool(byte)), shape).unwrap()
}

/// Deterministic mask bytes: `density` of every 8 positions are true.
pub fn pattern(count: usize, density: usize) -> Vec<u8> {
    (0..count)
        .map(|at| u8::from((at * 5 + 1) % 8 < density))
        .collect()
}

pub fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// For each shape, the row-major index into it of every position of the broadcast shape.
pub fn broadcast(shapes: &[&[usize]]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap();
    let out: Vec<usize> = (0..rank)
        .map(|dim| {
            let sizes: Vec<usize> = shapes
                .iter()
                .filter_map(|shape| (dim + shape.len()).checked_sub(rank).map(|at| shape[at]))
                .collect();
            if sizes.contains(&0) {
                0
            } else {
                sizes.into_iter().max().unwrap()
            }
        })
        .collect();

    let total = count(&out);
    let maps = shapes
        .iter()
        .map(|shape| {
            (0..total)
                .map(|flat| {
                    let mut rest = flat;
                    let mut index = 0;
                    let mut stride = 1;

                    for dim in (0..rank).rev() {
                        let coordinate = rest % out[dim].max(1);
                        rest /= out[dim].max(1);
                        if let Some(at) = (dim + shape.len()).checked_sub(rank) {
                            if shape[at] != 1 {
                                index += coordinate * stride;
                            }
                            stride *= shape[at];
                        }
                    }

                    index
                })
                .collect()
        })
        .collect();

    (out, maps)
}
