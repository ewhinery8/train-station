//! Shared helpers of the `half_div_floor_extents` tests: the independent scalar models of the two
//! floor-quotient classes of ATen's half `div_floor` and the canonical bit view.
use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, Tensor};

pub const INFINITY: f32 = f32::INFINITY;

pub fn half(values: &[f32], shape: &[usize], brain: bool) -> Tensor {
    if brain {
        Tensor::from_iter(values.iter().copied().map(Bf16::from_f32), shape).unwrap()
    } else {
        Tensor::from_iter(values.iter().copied().map(F16::from_f32), shape).unwrap()
    }
}

pub fn dtype(brain: bool) -> &'static Dtype {
    if brain { &BF16_DTYPE } else { &F16_DTYPE }
}

/// The canonical bits of F32 values: a NaN is one pattern (payloads are not part of the contract).
pub fn canonical_values(values: &[f32]) -> Vec<u32> {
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

/// The values of a half tensor widened to F32, as canonical bits.
pub fn canonical(tensor: &Tensor) -> Vec<u32> {
    let values = if tensor.dtype().identity() == F16_DTYPE.identity() {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .iter()
            .map(|value| value.to_f32())
            .collect()
    };

    canonical_values(&values)
}

/// `value` rounded to the half and widened again: the result of one half vector operation.
pub fn narrow(value: f32, brain: bool) -> f32 {
    if brain {
        Bf16::from_f32(value).to_f32()
    } else {
        F16::from_f32(value).to_f32()
    }
}

/// `c10::div_floor_floating` with `round` applied after every operation: the identity gives the
/// F32 body, a half narrowing the per-step half body.
fn floor_body(dividend: f32, divisor: f32, round: impl Fn(f32) -> f32) -> f32 {
    let basic = round(dividend / divisor);
    let remainder = round(dividend % divisor);

    // An infinite quotient of a finite dividend would make `a - mod` lose the dividend.
    let source = if basic.abs() == INFINITY && dividend.abs() != INFINITY {
        dividend
    } else {
        round(dividend - remainder)
    };

    let mut quotient = round(source / divisor);
    if remainder != 0.0 && ((divisor < 0.0) != (remainder < 0.0)) {
        quotient = round(quotient - 1.0);
    }

    let mut floor = quotient.floor();
    if round(quotient - floor) > 0.5 {
        floor = round(floor + 1.0);
    }

    if quotient == 0.0 {
        floor = 0.0f32.copysign(basic);
    }
    if divisor == 0.0 {
        floor = basic;
    }

    floor
}

/// The general class (any divisor but one element): every step rounds to the half.
pub fn general_values(dividends: &[f32], divisors: &[f32], brain: bool) -> Vec<f32> {
    dividends
        .iter()
        .zip(divisors)
        .map(|(&dividend, &divisor)| floor_body(dividend, divisor, |value| narrow(value, brain)))
        .collect()
}

/// The single-element class: the F32 floor quotient of `dividend` and the divisor's value, then
/// one narrowing.
pub fn single_values(dividends: &[f32], divisor: f32, brain: bool) -> Vec<f32> {
    dividends
        .iter()
        .map(|&dividend| narrow(floor_body(dividend, divisor, |value| value), brain))
        .collect()
}

/// The operand `values` of `shape` broadcast to `result` (equal ranks), in row-major order.
pub fn expanded(values: &[f32], shape: &[usize], result: &[usize]) -> Vec<f32> {
    let count: usize = result.iter().product();
    (0..count)
        .map(|linear| {
            let (mut rest, mut offset, mut stride) = (linear, 0, 1);

            for axis in (0..result.len()).rev() {
                let coordinate = rest % result[axis];
                rest /= result[axis];
                if shape[axis] != 1 {
                    offset += coordinate * stride;
                }
                stride *= shape[axis];
            }

            values[offset]
        })
        .collect()
}
