//! Helpers the child modules share: the staged `Update` expectation, half builders, IEEE spectrum.

use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, F32_DTYPE, Tensor, TensorError};

pub(super) const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];

#[derive(Clone, Copy, Debug)]
pub(super) enum Update {
    Add,
    Sub,
    Mul,
}

impl Update {
    pub(super) const ALL: [Update; 3] = [Update::Add, Update::Sub, Update::Mul];

    pub(super) fn out_of_place(self, first: &Tensor, second: &Tensor) -> Tensor {
        match self {
            Update::Add => first.add(second),
            Update::Sub => first.sub(second),
            Update::Mul => first.mul(second),
        }
        .unwrap()
    }

    pub(super) fn in_place(self, target: &mut Tensor, source: &Tensor) -> Result<(), TensorError> {
        match self {
            Update::Add => target.add_(source),
            Update::Sub => target.sub_(source),
            Update::Mul => target.mul_(source),
        }
    }

    /// The staged expectation: both operands widened, combined in F32, narrowed once. A rank-zero
    /// operand of another dtype reaches `add` and `sub` converted to the half first, and `mul`
    /// as its original value (ATen's `original_scalar_value`).
    pub(super) fn staged(self, operands: (&Tensor, &Tensor), dtype: &Dtype) -> Tensor {
        let (first, second) = operands;
        let wide = |tensor: &Tensor| tensor.cast(&F32_DTYPE).unwrap();
        let converted;
        let second = if second.shape().is_empty()
            && second.dtype().identity() != dtype.identity()
            && !matches!(self, Update::Mul)
        {
            converted = second.cast(dtype).unwrap();
            &converted
        } else {
            second
        };

        self.out_of_place(&wide(first), &wide(second))
            .cast(dtype)
            .unwrap()
    }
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

/// Values at every IEEE class of a half: the largest finite, a subnormal, signed zeros,
/// infinities and NaN, beside ordinary and tie-adjacent magnitudes.
pub(super) fn spectrum(dtype: &Dtype) -> Vec<f32> {
    let max = largest(dtype);
    let unit = if is_f16(dtype) {
        32.0
    } else {
        max / 128.0 / 2.0 + max / 256.0
    };
    let tiny = if is_f16(dtype) {
        2.0_f32.powi(-24)
    } else {
        2.0_f32.powi(-133)
    };

    vec![
        max,
        -max,
        unit / 2.0,
        -unit / 2.0,
        0.75 * unit / 2.0,
        tiny,
        -tiny,
        2.0 * tiny,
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
