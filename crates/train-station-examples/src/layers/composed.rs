//! Readable compositions of operations that also exist as one fused library operation: the
//! reference the fused-execution tutorial and the tests compare against. Each is written from
//! the mathematical definition with separate Tensor operations, so every intermediate is a
//! Tensor the reader can inspect (and a graph node the backward pass records).
use train_station::{ErrorKind, ReduceOptions, Tensor, TensorError, VarOptions};

use super::attention::causal_mask;
use super::norm::EPSILON;
use super::pooling::{Window, windows};

/// `softmax(q kᵀ / sqrt(d) [+ causal mask]) v` for `[batch, heads, length, d]` Tensors. Masked
/// scores are replaced by negative infinity, which softmax turns into exactly zero weight.
pub fn attention_composed(
    (query, key, value): (&Tensor, &Tensor, &Tensor),
    causal: bool,
) -> Result<Tensor, TensorError> {
    let shape = query.shape();
    let (length, width) = (shape[2], shape[3]);
    let scale = Tensor::scalar((width as f32).sqrt().recip())?;
    let scores = query.matmul(&key.transpose(-2, -1)?)?.mul(&scale)?;

    let scores = if causal {
        let blocked = Tensor::scalar(f32::NEG_INFINITY)?;
        scores.where_cond(&causal_mask(length)?, &blocked)?
    } else {
        scores
    };

    scores.softmax(-1)?.matmul(value)
}

/// Valid (no padding), stride-one 2-D convolution of `[N, C, H, W]` by `[O, C, K, K]` as a
/// multiply and a sum over every window: windows `[N, 1, C, H', W', K, K]` times the weight
/// `[1, O, C, 1, 1, K, K]`, summed over `C, K, K`. It materializes an `N * O * C * H' * W' * K * K`
/// product, which the fused `conv2d` never does.
pub fn conv2d_composed(
    input: &Tensor,
    (weight, bias): (&Tensor, Option<&Tensor>),
) -> Result<Tensor, TensorError> {
    let shape = weight.shape();
    let (outputs, channels, kernel) = (shape[0], shape[1], shape[2]);

    let patches = windows(
        input,
        Window {
            size: kernel,
            step: 1,
        },
    )?
    .unsqueeze(1)?;
    let taps = weight.reshape(&[1, outputs, channels, 1, 1, kernel, kernel])?;
    let summed = patches
        .mul(&taps)?
        .sum_dims(&ReduceOptions::new([2isize, 5, 6], false))?;

    match bias {
        Some(bias) => summed.add(&bias.reshape(&[1, outputs, 1, 1])?),
        None => Ok(summed),
    }
}

/// Group normalization of a compact `[N, C, ...]` Tensor with per-channel `gain` and `shift`
/// `[C]`: the channels are split into `groups` equal groups, each sample's group is normalized
/// by its own mean and biased variance (`epsilon` as in [`EPSILON`]), then scaled and shifted.
/// No running statistics exist, so training and inference are the same computation.
pub fn group_norm_composed(
    input: &Tensor,
    groups: usize,
    (gain, shift): (&Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    let shape = input.shape();

    if shape.len() < 2 || groups == 0 || !shape[1].is_multiple_of(groups) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "group normalization needs [samples, channels, ...] with a nonzero group count dividing the channels",
        ));
    }

    let (samples, channels) = (shape[0], shape[1]);
    let group_size = channels / groups * shape[2..].iter().product::<usize>();
    if group_size == 0 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "group normalization needs at least one value in each group",
        ));
    }

    let last = [-1isize];
    let grouped = input.reshape(&[samples, groups, group_size])?;
    let mean = grouped.mean_dims(&ReduceOptions::new(last, true))?;
    let variance = grouped.var_dims(&VarOptions::new(last, true, 0))?;
    let scale = variance.add(&Tensor::scalar(EPSILON)?)?.rsqrt()?;
    let normalized = grouped.sub(&mean)?.mul(&scale)?.reshape(shape)?;

    let mut broadcast = vec![1usize; shape.len()];
    broadcast[1] = channels;

    normalized
        .mul(&gain.reshape(&broadcast)?)?
        .add(&shift.reshape(&broadcast)?)
}
