//! Shared half helpers of the `half_remainder_extents` tests: the independent `f64` model of the
//! floor remainder, the staged F32 oracle and the canonical bit view.
use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, F32_DTYPE, Tensor};

pub const INFINITY: f32 = f32::INFINITY;
pub const NAN: f32 = f32::NAN;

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

pub fn widen(tensor: &Tensor) -> Tensor {
    tensor.cast(&F32_DTYPE).unwrap()
}

/// The values widened to F32, a NaN as one canonical pattern.
pub fn canonical(tensor: &Tensor) -> Vec<u32> {
    widen(tensor)
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| {
            if value.is_nan() {
                NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

pub fn lanes(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                NAN.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect()
}

pub fn assert_lanes(actual: &Tensor, expected: &[f32], label: &str) {
    assert_eq!(canonical(actual), lanes(expected), "{label}");
}

/// The largest finite and the smallest positive subnormal value of the half.
pub fn limits(brain: bool) -> (f32, f32) {
    if brain {
        (Bf16(0x7f7f).to_f32(), Bf16(1).to_f32())
    } else {
        (F16(0x7bff).to_f32(), F16(1).to_f32())
    }
}

/// The floor remainder of two exact values, computed in `f64` and narrowed to the half once: the
/// independent model of the body (`fmod` of two halves is exact, the corrected sum rounds once).
pub fn model(dividend: f32, divisor: f32, brain: bool) -> f32 {
    let (a, b) = (f64::from(dividend), f64::from(divisor));
    let modulus = a % b;
    let corrected = if modulus != 0.0 && ((b < 0.0) != (modulus < 0.0)) {
        modulus + b
    } else {
        modulus
    };
    let narrowed = half(&[corrected as f32], &[1], brain);

    widen(&narrowed).to_vec::<f32>().unwrap()[0]
}

/// The staged F32 oracle: the F32 remainder of the widened operands rounded once to the half.
pub fn staged(first: &Tensor, second: &Tensor, brain: bool) -> Tensor {
    widen(first)
        .remainder(&widen(second))
        .unwrap()
        .cast(dtype(brain))
        .unwrap()
}
