//! Shared half helpers of the `half_div_trunc` tests: the staged F32 oracles of ATen's two
//! truncation classes and the canonical bit view.
use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, F32_DTYPE, Tensor};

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

pub fn widen(tensor: &Tensor) -> Tensor {
    tensor.cast(&F32_DTYPE).unwrap()
}

/// The values widened to F32, a NaN as one canonical pattern (hardware payloads are not part of
/// the contract).
pub fn canonical(tensor: &Tensor) -> Vec<u32> {
    widen(tensor)
        .to_vec::<f32>()
        .unwrap()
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

/// The staged F32 oracle of the general class: `trunc(narrow(a / b))`.
pub fn general(first: &Tensor, second: &Tensor, brain: bool) -> Tensor {
    let quotient = widen(first).div(&widen(second)).unwrap();
    let rounded = widen(&quotient.cast(dtype(brain)).unwrap());

    rounded
        .div_trunc(&Tensor::scalar(1.0f32).unwrap())
        .unwrap()
        .cast(dtype(brain))
        .unwrap()
}

/// The staged F32 oracle of the single-element class: `narrow(trunc(a / b))`.
pub fn single(first: &Tensor, second: &Tensor, brain: bool) -> Tensor {
    widen(first)
        .div_trunc(&widen(second))
        .unwrap()
        .cast(dtype(brain))
        .unwrap()
}
