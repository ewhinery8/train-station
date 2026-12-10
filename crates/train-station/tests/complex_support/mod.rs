//! Shared fixtures of the complex `add`, `sub` and `mul` tests: the update enum, complex and
//! real tensors, and their component views.
#![allow(dead_code, clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE,
};

pub type Pair = (f64, f64);

pub const TARGETS: [&Dtype; 2] = [&C64_DTYPE, &C128_DTYPE];
pub const OTHERS: [&Dtype; 12] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];

#[derive(Clone, Copy, Debug)]
pub enum Update {
    Add,
    Sub,
    Mul,
}

impl Update {
    pub const ALL: [Update; 3] = [Update::Add, Update::Sub, Update::Mul];

    pub fn out_of_place(self, first: &Tensor, second: &Tensor) -> Result<Tensor, TensorError> {
        match self {
            Update::Add => first.add(second),
            Update::Sub => first.sub(second),
            Update::Mul => first.mul(second),
        }
    }

    pub fn in_place(self, target: &mut Tensor, source: &Tensor) -> Result<(), TensorError> {
        match self {
            Update::Add => target.add_(source),
            Update::Sub => target.sub_(source),
            Update::Mul => target.mul_(source),
        }
    }

    /// The component formulas of the update over real coordinates.
    pub fn expected(self, first: Pair, second: Pair) -> Pair {
        match self {
            Update::Add => (first.0 + second.0, first.1 + second.1),
            Update::Sub => (first.0 - second.0, first.1 - second.1),
            Update::Mul => (
                first.0 * second.0 - first.1 * second.1,
                first.0 * second.1 + first.1 * second.0,
            ),
        }
    }
}

pub fn is_complex(dtype: &Dtype) -> bool {
    dtype.caps().complex
}

pub fn is_bool(dtype: &Dtype) -> bool {
    dtype.identity() == BOOL_DTYPE.identity()
}

pub fn is_narrow(dtype: &Dtype) -> bool {
    dtype.identity() == C64_DTYPE.identity()
}

pub fn complex(values: &[Pair], shape: &[usize], dtype: &Dtype) -> Tensor {
    if is_narrow(dtype) {
        Tensor::from_iter(
            values
                .iter()
                .map(|&(re, im)| C64::new(re as f32, im as f32)),
            shape,
        )
    } else {
        Tensor::from_iter(values.iter().map(|&(re, im)| C128::new(re, im)), shape)
    }
    .unwrap()
}

pub fn pairs(tensor: &Tensor) -> Vec<Pair> {
    if is_narrow(tensor.dtype()) {
        tensor
            .to_vec::<C64>()
            .unwrap()
            .iter()
            .map(|z| (f64::from(z.re), f64::from(z.im)))
            .collect()
    } else {
        tensor
            .to_vec::<C128>()
            .unwrap()
            .iter()
            .map(|z| (z.re, z.im))
            .collect()
    }
}

/// A real, integer or Bool source holding the given values (Bool holds only 0 and 1).
pub fn real_source(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

/// A source of any dtype: complex ones carry an imaginary part, the others only their value.
pub fn source(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    if is_complex(dtype) {
        let components: Vec<Pair> = values.iter().map(|&value| (value, 0.5 * value)).collect();
        complex(&components, shape, dtype)
    } else {
        real_source(values, shape, dtype)
    }
}

pub fn source_pairs(tensor: &Tensor) -> Vec<Pair> {
    if is_complex(tensor.dtype()) {
        pairs(tensor)
    } else {
        tensor
            .cast(&F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(|value| (value, 0.0))
            .collect()
    }
}
