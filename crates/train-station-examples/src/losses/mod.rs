//! Loss functions composed from public Tensor operations, owned by the application.
//!
//! **Reductions are caller composition.** Every loss is split into a function that returns one
//! value per element, row or sample (reduction `none`) and, where a plain mean is the usual
//! choice, a function that averages it over every element (`ReduceOptions::all()`) so the result
//! is a rank-0 Tensor ready for `backward()`. A sum is `losses.sum()`, a mean is
//! `losses.mean()`. The one exception is the class losses, whose mean
//! divides by a sum of weights, not by a count; see [`ClassLossTerms`].
//!
//! `regression` holds the error, penalty and cosine losses, `classification` the logit,
//! class-index and distribution losses.
mod classification;
mod regression;

pub use classification::{
    ClassLossOptions, ClassLossTerms, DEFAULT_IGNORE_INDEX, bce_with_logits_elements,
    bce_with_logits_loss, cross_entropy, cross_entropy_terms, cross_entropy_with,
    cross_entropy_with_safe_mean, kl_div_elements, kl_div_loss, nll_loss_terms, nll_loss_with,
    nll_loss_with_safe_mean,
};
pub use regression::{
    absolute_error, cosine_distance, cosine_loss, cosine_similarity, huber_error, huber_loss,
    l1_loss, l1_penalty, l2_penalty, mse_loss, smooth_l1_error, smooth_l1_loss, squared_error,
};

use train_station::{ErrorKind, TensorError};

/// An argument outside the domain a loss is defined on, reported before any Tensor is built.
fn invalid(message: &str) -> TensorError {
    TensorError::new(ErrorKind::Execution, message)
}
