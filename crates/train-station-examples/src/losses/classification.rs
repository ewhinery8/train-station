//! Logit, class-index and distribution losses.
//!
//! Two rules keep an invalid producer from hiding behind `where_cond`, which only selects
//! values that already exist and cannot suppress an error raised while computing the unselected
//! one: an ignored label is replaced by a valid class **before** `gather` (an out-of-range label
//! that is not ignored stays an `ErrorKind::Index` error), and a zero probability is replaced by
//! `1` **before** `log`.
use train_station::{F32_DTYPE, I64_DTYPE, ReduceOptions, Tensor, TensorError};

use super::invalid;

/// Per-element binary cross entropy on logits `x` with targets `y` in `[0, 1]` (reduction
/// `none`): `(1 - y) * logaddexp(x, 0) + y * logaddexp(-x, 0)`.
///
/// `logaddexp` never exponentiates a large positive value, so a logit of `1000` is finite
/// where `log(sigmoid(x))` is not. The derivative with respect to `x` is `sigmoid(x) - y`,
/// which is `0.5 - y` at a zero logit. Targets outside `[0, 1]` are not checked.
pub fn bce_with_logits_elements(logits: &Tensor, targets: &Tensor) -> Result<Tensor, TensorError> {
    let zero = Tensor::scalar(0.0f32)?;
    let one = Tensor::scalar(1.0f32)?;
    let negative_part = one.sub(targets)?.mul(&logits.logaddexp(&zero)?)?;
    let positive_part = targets.mul(&logits.neg()?.logaddexp(&zero)?)?;
    negative_part.add(&positive_part)
}

/// Binary cross entropy on logits, PyTorch `binary_cross_entropy_with_logits`, mean over all
/// elements; the derivative with respect to `x` is `(sigmoid(x) - y) / n`.
pub fn bce_with_logits_loss(logits: &Tensor, targets: &Tensor) -> Result<Tensor, TensorError> {
    bce_with_logits_elements(logits, targets)?.mean()
}

/// Cross entropy of `[batch, classes]` logits against `[batch]` I64 class indices with the
/// default [`ClassLossOptions`]: the labels equal to [`DEFAULT_IGNORE_INDEX`] are ignored and the
/// mean is over the others, as PyTorch `cross_entropy` does. No weights or smoothing; see
/// [`cross_entropy_with`] for those and for an explicit `ignore_index`.
///
/// # Errors
/// As [`cross_entropy_with`]: other shapes or dtypes, or a label outside `0..classes` that is
/// not ignored (reported when the result is evaluated).
pub fn cross_entropy(logits: &Tensor, classes: &Tensor) -> Result<Tensor, TensorError> {
    cross_entropy_with(logits, classes, &ClassLossOptions::default())
}

/// The label PyTorch `cross_entropy` ignores unless told otherwise (`aten::cross_entropy_loss`).
pub const DEFAULT_IGNORE_INDEX: i64 = -100;

/// Options of the class-index losses; `Default` is unweighted, ignores [`DEFAULT_IGNORE_INDEX`]
/// (`-100`) and has no smoothing, as PyTorch `cross_entropy` does.
///
/// Any other negative label, and any label of `classes` or more, is an `Index` error and not a
/// silently dropped sample. The all-ignored or zero-total-weight mean is NaN as in PyTorch; the
/// `*_safe_mean` functions and [`ClassLossTerms::safe_mean`] give `0` there instead.
#[derive(Clone, Copy)]
pub struct ClassLossOptions<'a> {
    /// Per-class weights, F32 `[classes]`; any finite values. May require gradient.
    pub weights: Option<&'a Tensor>,
    /// Labels equal to this value contribute nothing: no loss, no weight, no gradient. `None`
    /// ignores no label, so `-100` is then an `Index` error like any other invalid label.
    pub ignore_index: Option<i64>,
    /// Smoothing `s` in `[0, 1]`: the target distribution is `(1 - s)` on the label plus `s / C`
    /// on every class, weighted by the class weights as PyTorch does.
    pub label_smoothing: f32,
}

impl Default for ClassLossOptions<'_> {
    fn default() -> Self {
        Self {
            weights: None,
            ignore_index: Some(DEFAULT_IGNORE_INDEX),
            label_smoothing: 0.0,
        }
    }
}

/// The per-sample parts of a class-index loss, shaped like the class-index Tensor.
///
/// `losses[i] = (1 - s) * w[y_i] * -logp[i, y_i] + s / C * sum_c w[c] * -logp[i, c]` and
/// `weights[i] = w[y_i]` (`1` without class weights); both are exactly `0` for an ignored
/// sample. Reductions are composed from these: `none` is `losses`, `sum` is [`Self::sum`], and
/// `mean` is [`Self::mean`], `sum(losses) / sum(weights)` (NaN at a zero total weight, as in
/// PyTorch), or [`Self::safe_mean`] for a zero there.
#[derive(Clone)]
pub struct ClassLossTerms {
    pub losses: Tensor,
    pub weights: Tensor,
}

impl ClassLossTerms {
    /// Sum of the per-sample losses.
    pub fn sum(&self) -> Result<Tensor, TensorError> {
        self.losses.sum()
    }

    /// `sum(losses) / sum(weights)`, the weighted mean, with IEEE division as PyTorch
    /// `reduction='mean'` has it: when the total weight is exactly `0` (every sample ignored, or
    /// every counted class has weight `0`) the mean is NaN, and so is the gradient of every
    /// sample that is not ignored. [`Self::safe_mean`] is the explicit zero-state path.
    pub fn mean(&self) -> Result<Tensor, TensorError> {
        self.losses.sum()?.div(&self.weights.sum()?)
    }

    /// The weighted mean with a defined zero state: when the total weight is exactly `0` the
    /// result is `0` with a zero gradient, never NaN. The denominator is replaced by `1` before
    /// the division and the quotient is then selected away, so no invalid division is formed.
    /// Otherwise it equals [`Self::mean`]; a NaN total weight propagates.
    pub fn safe_mean(&self) -> Result<Tensor, TensorError> {
        let total = self.weights.sum()?;
        let counted = total.ne(&Tensor::scalar(0.0f32)?)?;
        let denominator = total.where_cond(&counted, &Tensor::scalar(1.0f32)?)?;
        self.losses
            .sum()?
            .div(&denominator)?
            .where_cond(&counted, &Tensor::scalar(0.0f32)?)
    }
}

/// Per-sample negative log likelihood of `[batch, classes, ...]` log probabilities against
/// `[batch, ...]` I64 class indices, with the class axis at 1 as in [`cross_entropy`]; label
/// smoothing and weights as in [`ClassLossTerms`]. Log probabilities must be finite.
///
/// # Errors
/// Shapes or dtypes disagree, there is no class axis or it is empty (an empty batch or empty
/// trailing axes are accepted: `none` is empty, `sum` is `0` and `mean` is NaN as in PyTorch),
/// `label_smoothing` is outside `[0, 1]`, a label that is not ignored
/// is outside `0..classes` (reported when the result is evaluated), or an operation fails.
pub fn nll_loss_terms(
    log_probs: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<ClassLossTerms, TensorError> {
    let class_count = check_class_arguments(log_probs, classes, options)?;

    let weighted = match options.weights {
        Some(weights) => {
            let mut view = vec![1; log_probs.shape().len()];
            view[1] = class_count;
            log_probs.mul(&weights.reshape(&view)?)?
        }
        None => log_probs.clone(),
    };

    // Ignored labels become class 0 before the gather and are zeroed after it.
    let (safe, kept) = match options.ignore_index {
        Some(ignored) => {
            let kept = classes.ne(&Tensor::scalar(ignored)?)?;
            (classes.mul(&kept.cast(&I64_DTYPE)?)?, Some(kept))
        }
        None => (classes.clone(), None),
    };

    let picked = weighted.gather(1, &safe.unsqueeze(1)?)?.squeeze(Some(1))?;
    let mut losses = picked.neg()?;
    let smoothing = options.label_smoothing;

    if smoothing > 0.0 {
        let spread = weighted
            .sum_dims(&ReduceOptions::new([1isize], false))?
            .neg()?;
        let target_part = losses.mul(&Tensor::scalar(1.0 - smoothing)?)?;
        let spread_part = spread.mul(&Tensor::scalar(smoothing / class_count as f32)?)?;
        losses = target_part.add(&spread_part)?;
    }

    let mut weights = match options.weights {
        Some(table) => table
            .index_select(0, &safe.reshape(&[classes.numel()])?)?
            .reshape(classes.shape())?,
        None => Tensor::ones(classes.shape())?,
    };

    if let Some(kept) = &kept {
        let zero = Tensor::scalar(0.0f32)?;
        losses = losses.where_cond(kept, &zero)?;
        weights = weights.where_cond(kept, &zero)?;
    }

    Ok(ClassLossTerms { losses, weights })
}

/// Cross entropy per sample from `[batch, classes, ...]` logits: [`nll_loss_terms`] of
/// `log_softmax(logits, dim 1)`. Logits must be finite.
pub fn cross_entropy_terms(
    logits: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<ClassLossTerms, TensorError> {
    nll_loss_terms(&logits.log_softmax(1)?, classes, options)
}

/// Weighted mean negative log likelihood; NaN at a zero total weight, see
/// [`ClassLossTerms::mean`]. [`nll_loss_with_safe_mean`] is the explicit zero-state path.
pub fn nll_loss_with(
    log_probs: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<Tensor, TensorError> {
    nll_loss_terms(log_probs, classes, options)?.mean()
}

/// Weighted mean cross entropy with class weights, ignore mask and label smoothing, matching
/// PyTorch `cross_entropy(reduction='mean')`, including NaN at a zero total weight; see
/// [`ClassLossTerms::mean`]. [`cross_entropy_with_safe_mean`] is the explicit zero-state path.
pub fn cross_entropy_with(
    logits: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<Tensor, TensorError> {
    cross_entropy_terms(logits, classes, options)?.mean()
}

/// [`nll_loss_with`] with the zero state of [`ClassLossTerms::safe_mean`]: `0` and a zero
/// gradient where the total weight is exactly `0`.
pub fn nll_loss_with_safe_mean(
    log_probs: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<Tensor, TensorError> {
    nll_loss_terms(log_probs, classes, options)?.safe_mean()
}

/// [`cross_entropy_with`] with the zero state of [`ClassLossTerms::safe_mean`]: `0` and a zero
/// gradient where the total weight is exactly `0`.
pub fn cross_entropy_with_safe_mean(
    logits: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<Tensor, TensorError> {
    cross_entropy_terms(logits, classes, options)?.safe_mean()
}

/// Validates metadata only (no host read of values) and returns the class count.
fn check_class_arguments(
    scores: &Tensor,
    classes: &Tensor,
    options: &ClassLossOptions<'_>,
) -> Result<usize, TensorError> {
    let shape = scores.shape();

    if shape.len() < 2 || shape[1] == 0 {
        return Err(invalid(
            "class scores need shape [batch, classes, ...] with at least one class",
        ));
    }
    let expected = [&shape[..1], &shape[2..]].concat();
    if classes.shape() != expected || classes.dtype().identity() != I64_DTYPE.identity() {
        return Err(invalid("class indices must be I64 shaped [batch, ...]"));
    }

    if let Some(weights) = options.weights
        && (weights.shape() != [shape[1]] || weights.dtype().identity() != F32_DTYPE.identity())
    {
        return Err(invalid("class weights must be F32 shaped [classes]"));
    }

    if !(0.0..=1.0).contains(&options.label_smoothing) {
        return Err(invalid("label smoothing must lie in [0, 1]"));
    }

    Ok(shape[1])
}

/// KL-divergence terms per element for log probabilities `log_input` and probabilities `target`:
/// `target * (ln(target) - log_input)`, the PyTorch `kl_div(log_target=False)` value.
///
/// A target of exactly `0` contributes `0`: both operands of the term are replaced (the target by
/// `1`, the log input by `0`) before the `log` and the subtraction, and the term is then selected
/// to `0`, so the value, the derivative with respect to `log_input` (`-target`, `0` there) and the
/// derivative with respect to `target` (`0` there) are finite even where `log_input` is `-inf`,
/// `+inf` or NaN. PyTorch's `xlogy(target, target) - target * log_input` differs exactly there:
/// its value is NaN (`0 * +-inf`, `0 * NaN`) and its derivative with respect to `target` is NaN
/// (`xlogy`'s `grad * target / target` at `0 / 0`); the finite zero is the contract of the
/// matrix row 11 guarantee. A negative target gives NaN in its element (`log` of a negative
/// number is NaN, as the `xlogy` of PyTorch's `kl_div` gives) and a NaN target propagates; neither
/// is hidden and neither reaches another element. Shapes must broadcast.
pub fn kl_div_elements(log_input: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    let impossible = target.eq(&Tensor::scalar(0.0f32)?)?;
    let safe = Tensor::scalar(1.0f32)?.where_cond(&impossible, target)?;
    let safe_input = Tensor::scalar(0.0f32)?.where_cond(&impossible, log_input)?;
    let term = target.mul(&safe.log()?.sub(&safe_input)?)?;
    Tensor::scalar(0.0f32)?.where_cond(&impossible, &term)
}

/// `sum(kl_div_elements) / batch`, PyTorch `kl_div(reduction="batchmean")`: the batch is axis 0
/// (a rank-0 input counts as one sample).
pub fn kl_div_loss(log_input: &Tensor, target: &Tensor) -> Result<Tensor, TensorError> {
    let terms = kl_div_elements(log_input, target)?;
    let batch = terms.shape().first().copied().unwrap_or(1);
    terms.sum()?.div(&Tensor::scalar(batch as f32)?)
}
