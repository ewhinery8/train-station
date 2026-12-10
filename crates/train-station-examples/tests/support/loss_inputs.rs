//! Inputs shared by the loss test targets: leaf tensors, label tensors, the class-loss logits
//! rows and the stable scalar functions the references are written with.

use train_station::Tensor;

pub fn leaf(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub fn softplus(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

pub fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

pub fn mean_all(tensor: &Tensor) -> Tensor {
    tensor.mean().unwrap()
}

pub fn logits_leaf(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(data)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

pub fn labels(classes: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(classes).unwrap().reshape(shape).unwrap()
}

pub const ROWS: [f32; 12] = [2.0, 1.0, 0.0, -1.0, 0.5, 0.5, 0.5, 0.5, -3.0, 4.0, 1.0, 0.0];

pub fn errors(prediction: &[f32], target: &[f32]) -> Vec<f64> {
    prediction
        .iter()
        .zip(target)
        .map(|(left, right)| f64::from(*left) - f64::from(*right))
        .collect()
}

pub fn sum_all(tensor: &Tensor) -> Tensor {
    tensor.sum().unwrap()
}
