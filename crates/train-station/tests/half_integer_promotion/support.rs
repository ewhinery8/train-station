use train_station::{BF16_DTYPE, Bf16, Dtype, F16, F16_DTYPE, Tensor};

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

pub(crate) const HALVES: [&Dtype; 2] = [&F16_DTYPE, &BF16_DTYPE];

pub(crate) fn dtype_of(tensor: &Tensor) -> &'static str {
    tensor.dtype().identity().name
}
