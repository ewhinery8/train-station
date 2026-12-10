//! Helpers the child modules share: the staged quotient, half builders, IEEE spectrum.

use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, F32_DTYPE, Tensor};

pub(super) const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];

/// The staged expectation: both operands widened, divided in F32, narrowed once. A rank-zero
/// divisor of another dtype is read as its original value (ATen's `original_scalar_value`).
pub(super) fn staged(first: &Tensor, second: &Tensor, dtype: &Dtype) -> Tensor {
    let wide = |tensor: &Tensor| tensor.cast(&F32_DTYPE).unwrap();

    wide(first).div(&wide(second)).unwrap().cast(dtype).unwrap()
}

pub(super) fn half(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

/// The exact bit patterns of a half tensor, with every NaN folded to one pattern.
pub(super) fn bits(tensor: &Tensor) -> Vec<u16> {
    let canonical = |word: u16, nan: bool, quiet: u16| if nan { quiet } else { word };

    if tensor.dtype().identity() == F16_DTYPE.identity() {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| canonical(value.0, value.to_f32().is_nan(), 0x7e00))
            .collect()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .iter()
            .map(|value| canonical(value.0, value.to_f32().is_nan(), 0x7fc0))
            .collect()
    }
}

pub(super) fn is_f16(dtype: &Dtype) -> bool {
    dtype.identity() == F16_DTYPE.identity()
}

pub(super) fn largest(dtype: &Dtype) -> f32 {
    if is_f16(dtype) {
        65504.0
    } else {
        3.389_531_4e38
    }
}

pub(super) fn smallest(dtype: &Dtype) -> f32 {
    if is_f16(dtype) {
        2.0_f32.powi(-24)
    } else {
        2.0_f32.powi(-133)
    }
}

/// The bit patterns of `values` with every NaN folded to one, so that NaN compares equal.
pub(super) fn words(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                f32::NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

pub(super) fn f32_values(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}

/// Values at every IEEE class of a half: the largest finite, subnormals, signed zeros,
/// infinities and NaN, beside ordinary and tie-adjacent magnitudes.
pub(super) fn spectrum(dtype: &Dtype) -> Vec<f32> {
    let max = largest(dtype);
    let tiny = smallest(dtype);
    vec![
        max,
        -max,
        0.5,
        -0.5,
        0.75,
        tiny,
        -tiny,
        3.0 * tiny,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        -1.5,
        0.1,
        3.0,
    ]
}

/// All pairs of the spectrum as two aligned vectors.
pub(super) fn pairs(dtype: &Dtype) -> (Tensor, Tensor) {
    let values = spectrum(dtype);
    let (mut left, mut right) = (Vec::new(), Vec::new());

    for &first in &values {
        for &second in &values {
            left.push(first);
            right.push(second);
        }
    }
    let count = left.len();

    (half(&left, &[count], dtype), half(&right, &[count], dtype))
}
