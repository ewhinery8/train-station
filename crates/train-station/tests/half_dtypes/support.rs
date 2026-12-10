use train_station::{BF16_DTYPE, Bf16, Bool, Dtype, F16, F16_DTYPE, Tensor};

pub(crate) fn tensor(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

pub(crate) fn values(tensor: &Tensor) -> Vec<f32> {
    if tensor.dtype().identity() == F16_DTYPE.identity() {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .into_iter()
            .map(F16::to_f32)
            .collect()
    } else if tensor.dtype().identity() == BF16_DTYPE.identity() {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .into_iter()
            .map(Bf16::to_f32)
            .collect()
    } else {
        tensor.to_vec::<f32>().unwrap()
    }
}

pub(crate) fn round(value: f32, dtype: &Dtype) -> f32 {
    if dtype.identity() == F16_DTYPE.identity() {
        F16::from_f32(value).to_f32()
    } else {
        Bf16::from_f32(value).to_f32()
    }
}

pub(crate) fn bools(tensor: &Tensor) -> Vec<u8> {
    tensor
        .to_vec::<Bool>()
        .unwrap()
        .into_iter()
        .map(|value| value.0)
        .collect()
}

pub(crate) fn half_bits(bits: &[u16], dtype: &Dtype) -> Tensor {
    if dtype.identity() == F16_DTYPE.identity() {
        Tensor::from_iter(bits.iter().map(|&value| F16(value)), &[bits.len()]).unwrap()
    } else {
        Tensor::from_iter(bits.iter().map(|&value| Bf16(value)), &[bits.len()]).unwrap()
    }
}

/// The independent F32 staging of the two PyTorch truncation classes for one element.
pub(crate) fn staged_quotient(operands: (f32, f32), single: bool, dtype: &Dtype) -> f32 {
    let (dividend, divisor) = operands;
    let quotient = dividend / divisor;
    if single {
        round(quotient.trunc(), dtype)
    } else {
        round(quotient, dtype).trunc()
    }
}
