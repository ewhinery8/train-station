//! Training-loop policies the application owns: early stopping on a validation metric and what
//! to do when a gradient is not finite. Both are ordinary values and functions; the Tensor
//! library has no trainer, hook or callback, and nothing here is called on the application's
//! behalf.
//!
//! Observation boundaries are explicit. [`EarlyStopping::observe`] takes a host `f32` that
//! the caller chose to read (once per epoch). [`finite_gradient_step`] reads one Bool per
//! update: `isfinite().all()` over the gradients is a Tensor reduction and the single read
//! decides whether the update may run.
use train_station::{Bool, Tensor, TensorError};

use crate::ExampleError;

/// What the application does with an update whose gradient contains NaN or an infinity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NonFinitePolicy {
    /// Do not run the update: parameters, optimizer state and step counts stay as they were
    /// and the caller continues with the next batch. The caller clears the gradients.
    Skip,
    /// Fail the run with [`ExampleError::Check`]; nothing was modified.
    Error,
}

/// Whether [`finite_gradient_step`] ran the update.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum StepOutcome {
    Applied,
    Skipped,
}

/// Whether every element of every tensor is finite: a Tensor-side reduction and one scalar read.
fn all_finite(tensors: &[&Tensor]) -> Result<bool, TensorError> {
    let mut verdict: Option<Tensor> = None;
    for tensor in tensors {
        let finite = tensor.isfinite()?.all()?;
        verdict = Some(match verdict {
            Some(previous) => previous.logical_and(&finite)?,
            None => finite,
        });
    }
    let Some(verdict) = verdict else {
        return Ok(true);
    };
    // Observation boundary: one Bool decides whether the data may be used.
    Ok(verdict.to_vec::<Bool>()?[0] == Bool(1))
}

/// Whether every present gradient is entirely finite (absent gradients are skipped).
pub fn gradients_finite(gradients: &[Option<Tensor>]) -> Result<bool, TensorError> {
    let present: Vec<&Tensor> = gradients.iter().flatten().collect();
    all_finite(&present)
}

/// Runs `apply` (clip, then the optimizer step) only when every gradient is finite.
///
/// The check comes first on purpose: `clip_global_norm` of a NaN gradient turns every
/// gradient NaN and a step with a NaN gradient writes NaN into the parameter and into the
/// optimizer's moments, none of which an application can undo. With [`NonFinitePolicy::Skip`]
/// or `Error` and a nonfinite gradient `apply` is never called, so parameters, optimizer state
/// and step counts are bit-for-bit what they were.
pub fn finite_gradient_step(
    policy: NonFinitePolicy,
    gradients: &[Option<Tensor>],
    apply: impl FnOnce(&[Option<Tensor>]) -> Result<(), TensorError>,
) -> Result<StepOutcome, ExampleError> {
    if gradients_finite(gradients)? {
        apply(gradients)?;
        return Ok(StepOutcome::Applied);
    }

    match policy {
        NonFinitePolicy::Skip => Ok(StepOutcome::Skipped),
        NonFinitePolicy::Error => Err(ExampleError::Check(
            "a gradient is not finite; the update was not applied".to_owned(),
        )),
    }
}

/// What [`EarlyStopping::observe`] concluded about one epoch's metric.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Verdict {
    /// A new best: save the checkpoint now.
    Improved,
    /// No improvement yet, but fewer than `patience` consecutive epochs without one.
    Waiting,
    /// `patience` consecutive epochs without improvement: end training.
    Stop,
}

/// Early stopping on a metric where lower is better (a validation loss). A metric improves when
/// it is finite and below `best - min_delta`; a NaN or infinite metric never improves, so a
/// diverged epoch counts against patience instead of becoming the best.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarlyStopping {
    patience: usize,
    min_delta: f32,
    best: Option<f32>,
    stale: usize,
    observed: usize,
}

impl EarlyStopping {
    /// `patience` consecutive epochs without improvement stop the run; it must be at least 1.
    /// `min_delta` is the smallest decrease that counts, finite and not negative.
    pub fn new(patience: usize, min_delta: f32) -> Result<Self, ExampleError> {
        if patience == 0 || !min_delta.is_finite() || min_delta < 0.0 {
            return Err(ExampleError::Check(format!(
                "early stopping needs patience >= 1 and a finite min_delta >= 0, got {patience} and {min_delta}"
            )));
        }

        Ok(Self {
            patience,
            min_delta,
            best: None,
            stale: 0,
            observed: 0,
        })
    }

    /// Records one epoch's metric.
    pub fn observe(&mut self, metric: f32) -> Verdict {
        self.observed += 1;

        let improved =
            metric.is_finite() && self.best.is_none_or(|best| metric < best - self.min_delta);

        if improved {
            self.best = Some(metric);
            self.stale = 0;
            return Verdict::Improved;
        }

        self.stale += 1;
        if self.stale >= self.patience {
            Verdict::Stop
        } else {
            Verdict::Waiting
        }
    }

    /// The best metric so far, `None` before the first finite one.
    #[inline]
    pub const fn best(&self) -> Option<f32> {
        self.best
    }

    /// Consecutive epochs since the last improvement.
    #[inline]
    pub const fn stale(&self) -> usize {
        self.stale
    }

    /// Epochs observed.
    #[inline]
    pub const fn observed(&self) -> usize {
        self.observed
    }
}
