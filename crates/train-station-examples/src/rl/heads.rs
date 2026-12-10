//! Action distributions as pure Tensor functions: a categorical over discrete commands and a
//! diagonal Gaussian over continuous ones. Each takes the network output (logits, or a mean
//! with a log standard deviation) and returns a log probability or entropy that the caller can
//! differentiate.
use train_station::{ReduceOptions, Tensor, TensorError};

/// `0.5 ln(2 pi)`.
const HALF_LOG_TWO_PI: f32 = 0.918_938_5;
/// Uniform draws are clamped into `[UNIFORM_FLOOR, 1 - UNIFORM_FLOOR]` so `log(-log u)` is finite.
const UNIFORM_FLOOR: f32 = 1e-7;

/// Sums over axis 1 and keeps it, `[B, K] -> [B, 1]`.
fn row_sum(values: &Tensor) -> Result<Tensor, TensorError> {
    values.sum_dims(&ReduceOptions::new([1isize], true))
}

/// `log softmax(logits)[action]`: `logits` is `[B, A]`, `actions` is I64 `[B, 1]`, the result is
/// `[B, 1]`.
pub fn categorical_log_prob(logits: &Tensor, actions: &Tensor) -> Result<Tensor, TensorError> {
    logits.log_softmax(1)?.gather(1, actions)
}

/// `-sum_a p_a log p_a` of each row: `[B, A] -> [B, 1]`.
pub fn categorical_entropy(logits: &Tensor) -> Result<Tensor, TensorError> {
    let log_probs = logits.log_softmax(1)?;
    row_sum(&log_probs.exp()?.mul(&log_probs)?)?.neg()
}

/// One draw per row from `softmax(logits)` by the Gumbel-max trick: `argmax(logits + g)` with
/// `g = -log(-log u)` and `u` uniform in `[0, 1)`. `uniform` is `[B, A]`; the result is I64
/// `[B, 1]`. The draw is not differentiable.
pub fn sample_categorical(logits: &Tensor, uniform: &Tensor) -> Result<Tensor, TensorError> {
    let floored = uniform.clamp(UNIFORM_FLOOR, 1.0 - UNIFORM_FLOOR)?;
    let gumbel = floored.log()?.neg()?.log()?.neg()?;
    logits.add(&gumbel)?.argmax(Some(1), true)
}

/// `log N(action; mean, exp(log_std)^2)` summed over the action dimension:
/// `sum_d (-0.5 z_d^2 - log_std_d - 0.5 ln(2 pi))` with `z = (action - mean) / exp(log_std)`.
/// `action` and `mean` are `[B, D]`, `log_std` is `[D]`; the result is `[B, 1]`.
pub fn gaussian_log_prob(
    action: &Tensor,
    mean: &Tensor,
    log_std: &Tensor,
) -> Result<Tensor, TensorError> {
    let standardized = action.sub(mean)?.div(&log_std.exp()?)?;
    let per_axis = standardized
        .square()?
        .mul_scalar(-0.5f32)?
        .sub(&log_std.add_scalar(HALF_LOG_TWO_PI)?)?;
    row_sum(&per_axis)
}

/// Entropy of the Gaussian, the same for every observation: `sum_d (log_std_d + 0.5 ln(2 pi e))`
/// as a rank-0 Tensor.
pub fn gaussian_entropy(log_std: &Tensor) -> Result<Tensor, TensorError> {
    log_std.add_scalar(HALF_LOG_TWO_PI + 0.5)?.sum()
}

/// Bounds of a state-dependent log standard deviation (Haarnoja et al., 2018,
/// <https://arxiv.org/abs/1812.05905>; the range CleanRL uses).
pub const LOG_STD_MIN: f32 = -5.0;
pub const LOG_STD_MAX: f32 = 2.0;

/// Maps a raw network output into `[LOG_STD_MIN, LOG_STD_MAX]` smoothly:
/// `min + 0.5 (max - min) (tanh(raw) + 1)`. A hard clamp of an output has zero gradient outside
/// the range and would trap the head there; this form keeps a small gradient everywhere.
pub fn soft_log_std(raw: &Tensor) -> Result<Tensor, TensorError> {
    let half_range = 0.5 * (LOG_STD_MAX - LOG_STD_MIN);
    raw.tanh()?
        .add_scalar(1.0f32)?
        .mul_scalar(half_range)?
        .add_scalar(LOG_STD_MIN)
}

/// `ln(1 - tanh(u)^2)` of each entry, in the form `2 (ln 2 - u - softplus(-2u))`, which stays
/// finite for any `|u|` (the direct form underflows to `ln 0` once `tanh(u)` rounds to 1).
fn log_tanh_slope(pre_tanh: &Tensor) -> Result<Tensor, TensorError> {
    let softplus = pre_tanh
        .mul_scalar(-2.0f32)?
        .logaddexp(&Tensor::scalar(0.0f32)?)?;
    pre_tanh
        .neg()?
        .add_scalar(std::f32::consts::LN_2)?
        .sub(&softplus)?
        .mul_scalar(2.0f32)
}

/// Log density of `a = tanh(u)` when `u ~ N(mean, exp(log_std)^2)`: the Gaussian log density of
/// `u` minus the change-of-variables term `sum_d ln(1 - tanh(u_d)^2)`. `pre_tanh`, `mean` and
/// `log_std` are `[B, D]`; the result is `[B, 1]`.
pub fn squashed_log_prob(
    pre_tanh: &Tensor,
    mean: &Tensor,
    log_std: &Tensor,
) -> Result<Tensor, TensorError> {
    let density = gaussian_log_prob(pre_tanh, mean, log_std)?;
    density.sub(&row_sum(&log_tanh_slope(pre_tanh)?)?)
}

/// One reparameterized draw of a tanh-squashed Gaussian: `u = mean + exp(log_std) * noise`,
/// `action = tanh(u)` in `(-1, 1)`, and the exact log density of that action. `noise` is
/// standard normal `[B, D]`; gradients reach `mean` and `log_std` through both outputs.
pub fn squashed_sample(
    mean: &Tensor,
    log_std: &Tensor,
    noise: &Tensor,
) -> Result<(Tensor, Tensor), TensorError> {
    let pre_tanh = mean.add(&log_std.exp()?.mul(noise)?)?;
    let log_prob = squashed_log_prob(&pre_tanh, mean, log_std)?;
    Ok((pre_tanh.tanh()?, log_prob))
}

/// The evaluation action of a squashed Gaussian: `tanh(mean)`, its median (the squash is
/// monotonic, so the median of the draw is the squash of the median).
pub fn squashed_mode(mean: &Tensor) -> Result<Tensor, TensorError> {
    mean.tanh()
}
