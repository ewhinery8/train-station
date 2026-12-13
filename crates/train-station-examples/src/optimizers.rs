//! User-owned optimizer state over ordinary Tensors. Nothing here is a framework: each struct
//! holds hyperparameters plus one Tensor per parameter and state kind, and `step` applies the
//! printed equations under `no_grad` with in-place Tensor operations.
//!
//! Gradients are passed explicitly (`gradients_of` reads them from the leaves), which lets the
//! caller clip or rescale them first. [`ClippedAdamW`] reads the published gradient itself, clips
//! it, writes it back and then clears it. A parameter whose gradient is `None` was unused: it is
//! skipped entirely (no state change, no step count). A present all-zero gradient is a real
//! update: momentum decays, Adam moments decay and weight decay applies.
//!
//! Parameters and gradients of [`Sgd`], [`AdamW`], [`RmsProp`] and [`Adagrad`] are F32 (a different
//! dtype is [`ErrorKind::Dtype`]). [`ClippedAdamW`] also accepts F64 and BF16. Every `step` first
//! checks that the parameter, gradient and state counts agree and that each present gradient has
//! its parameter's shape, then updates: a refused step changes no parameter, state or step count.
mod adagrad;
mod clipped_adamw;
mod rmsprop;

pub use crate::optimizers::adagrad::{Adagrad, AdagradSettings};
pub use crate::optimizers::clipped_adamw::{ClippedAdamW, ClippedAdamWSettings};
pub use crate::optimizers::rmsprop::{RmsProp, RmsPropSettings};

use train_station::{ErrorKind, F32_DTYPE, Tensor, TensorError, no_grad};

/// Gradients of the leaves in order; `None` for a parameter the loss never used.
pub fn gradients_of(parameters: &[Tensor]) -> Vec<Option<Tensor>> {
    parameters.iter().map(Tensor::grad).collect()
}

/// Clears each leaf's published gradient; [`ClippedAdamW::step`] also clears it after updating.
pub fn zero_gradients(parameters: &[Tensor]) -> Result<(), TensorError> {
    parameters.iter().try_for_each(Tensor::zero_grad)
}

/// Scales all gradients by `min(1, max_norm / (global_norm + 1e-6))` and returns the global
/// norm `sqrt(sum_i sum(g_i^2))` before clipping, as a rank-0 Tensor (no host copy).
///
/// The `1e-6` offset prevents division by zero; zero gradients remain zero. A norm plus `1e-6`
/// at or below `max_norm` scales by exactly 1; `max_norm = 0` zeroes every finite gradient.
/// It does not check finiteness: a NaN gradient makes the norm and every gradient
/// NaN, and an infinite one makes the norm infinite, its own element NaN and every finite element
/// zero, so call [`crate::loop_policies::finite_gradient_step`] before clipping.
///
/// # Errors
/// `max_norm` is NaN or negative ([`ErrorKind::Shape`]) or a present gradient is not F32
/// ([`ErrorKind::Dtype`]); the gradients are then unchanged.
pub fn clip_global_norm(
    gradients: &mut [Option<Tensor>],
    max_norm: f32,
) -> Result<Tensor, TensorError> {
    if max_norm.is_nan() || max_norm < 0.0 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("clipping needs a max_norm that is not NaN and not negative, got {max_norm}"),
        ));
    }

    for gradient in gradients.iter().flatten() {
        check_f32(gradient, "gradient")?;
    }

    let _guard = no_grad();
    let mut total: Option<Tensor> = None;
    for gradient in gradients.iter().flatten() {
        let squared = gradient.square()?.sum()?;
        total = Some(match total {
            Some(sum) => sum.add(&squared)?,
            None => squared,
        });
    }

    let norm = match total {
        Some(sum) => sum.sqrt()?,
        None => Tensor::scalar(0.0f32)?,
    };

    let coefficient = Tensor::scalar(max_norm)?
        .div(&norm.add(&Tensor::scalar(1e-6f32)?)?)?
        .clamp(0.0, 1.0)?;

    for gradient in gradients.iter_mut().flatten() {
        *gradient = gradient.mul(&coefficient)?;
    }

    Ok(norm)
}

fn check_f32(tensor: &Tensor, role: &str) -> Result<(), TensorError> {
    if *tensor.dtype() == F32_DTYPE {
        return Ok(());
    }
    Err(TensorError::new(
        ErrorKind::Dtype,
        format!(
            "optimizers work on F32 tensors, the {role} is {:?}",
            tensor.dtype()
        ),
    ))
}

fn zeros_like(parameters: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
    parameters
        .iter()
        .map(|parameter| {
            check_f32(parameter, "parameter")?;
            Tensor::zeros(parameter.shape())
        })
        .collect()
}

/// Refuses a step before anything changes: the parameter, gradient and state counts agree, every
/// parameter is F32 and every present gradient is F32 with its parameter's shape (a one-element
/// gradient would otherwise broadcast over the parameter).
fn check_step(
    parameters: &[Tensor],
    gradients: &[Option<Tensor>],
    state: usize,
) -> Result<(), TensorError> {
    if parameters.len() != gradients.len() || parameters.len() != state {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!(
                "a step needs one gradient slot and one state slot per parameter, got {} parameters, {} gradients and state for {state}",
                parameters.len(),
                gradients.len()
            ),
        ));
    }

    for (index, (parameter, gradient)) in parameters.iter().zip(gradients).enumerate() {
        let Some(gradient) = gradient else { continue };
        check_f32(parameter, "parameter")?;
        check_f32(gradient, "gradient")?;

        if gradient.shape() != parameter.shape() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "gradient {index} has shape {:?} but its parameter has {:?}",
                    gradient.shape(),
                    parameter.shape()
                ),
            ));
        }
    }

    Ok(())
}

fn check_state_shape(parameter: &Tensor, state: &Tensor) -> Result<(), TensorError> {
    if parameter.shape() != state.shape() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "optimizer state must have its parameter's shape",
        ));
    }
    Ok(())
}

/// SGD with momentum `m`; `lr` is the learning rate, `g` the gradient, `v` the velocity.
///
/// `v = m * v + g`; plain: `p = p - lr * v`; Nesterov: `p = p - lr * (g + m * v)`.
/// The first momentum buffer is the gradient itself. Zero momentum skips the buffer entirely.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdSettings {
    pub learning_rate: f32,
    pub momentum: f32,
    pub nesterov: bool,
}

/// SGD optimizer state: the velocity buffers and scalar Tensors for [`SgdSettings`].
pub struct Sgd {
    settings: SgdSettings,
    velocity: Vec<Tensor>,
    has_velocity: Vec<bool>,
    learning_rate: Tensor,
    momentum: Tensor,
}

impl Sgd {
    /// # Errors
    /// Negative or NaN learning rate/momentum, Nesterov without positive momentum (`Shape`),
    /// or non-F32 parameters (`Dtype`). Nonnegative infinity is accepted, as in LibTorch.
    pub fn new(settings: SgdSettings, parameters: &[Tensor]) -> Result<Self, TensorError> {
        if settings.learning_rate.is_nan()
            || settings.learning_rate < 0.0
            || settings.momentum.is_nan()
            || settings.momentum < 0.0
            || (settings.nesterov && settings.momentum <= 0.0)
        {
            return Err(TensorError::new(ErrorKind::Shape, "invalid SGD settings"));
        }

        Ok(Self {
            settings,
            velocity: zeros_like(parameters)?,
            has_velocity: vec![false; parameters.len()],
            learning_rate: Tensor::scalar(settings.learning_rate)?,
            momentum: Tensor::scalar(settings.momentum)?,
        })
    }

    #[inline]
    pub const fn settings(&self) -> SgdSettings {
        self.settings
    }

    #[inline]
    pub fn velocity(&self) -> &[Tensor] {
        &self.velocity
    }

    pub fn step(
        &mut self,
        parameters: &mut [Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), TensorError> {
        check_step(parameters, gradients, self.velocity.len())?;

        for ((parameter, gradient), velocity) in
            parameters.iter().zip(gradients).zip(&self.velocity)
        {
            if gradient.is_some() {
                check_state_shape(parameter, velocity)?;
            }
        }

        let _guard = no_grad();
        for (index, ((parameter, gradient), velocity)) in parameters
            .iter_mut()
            .zip(gradients)
            .zip(&mut self.velocity)
            .enumerate()
        {
            let Some(gradient) = gradient else { continue };
            if self.settings.momentum == 0.0 {
                parameter.sub_(&gradient.mul(&self.learning_rate)?)?;
                continue;
            }

            if self.has_velocity[index] {
                velocity.mul_(&self.momentum)?;
                velocity.add_(gradient)?;
            } else {
                *velocity = gradient.detach();
                self.has_velocity[index] = true;
            }

            let direction = if self.settings.nesterov {
                gradient.add(&velocity.mul(&self.momentum)?)?
            } else {
                velocity.clone()
            };

            parameter.sub_(&direction.mul(&self.learning_rate)?)?;
        }

        Ok(())
    }
}

/// AdamW (decoupled weight decay) with optional AMSGrad, per parameter step count `t`:
///
/// `p = p * (1 - lr * wd)`; `m = b1 * m + (1 - b1) * g`; `v = b2 * v + (1 - b2) * g^2`;
/// AMSGrad: `v_max = max(v_max, v)` and `v_max` replaces `v` below;
/// `p = p - (lr / (1 - b1^t)) * m / (sqrt(v) / sqrt(1 - b2^t) + eps)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWSettings {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub amsgrad: bool,
}

impl AdamWSettings {
    fn check(self) -> Result<(), TensorError> {
        if self.learning_rate.is_nan()
            || self.learning_rate < 0.0
            || self.epsilon.is_nan()
            || self.epsilon < 0.0
            || self.weight_decay.is_nan()
            || self.weight_decay < 0.0
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
        {
            return Err(TensorError::new(ErrorKind::Shape, "invalid AdamW settings"));
        }

        Ok(())
    }
}

/// AdamW optimizer state: per-parameter step counts, moments and scalar Tensors for
/// [`AdamWSettings`].
pub struct AdamW {
    settings: AdamWSettings,
    steps: Vec<u64>,
    first_moment: Vec<Tensor>,
    second_moment: Vec<Tensor>,
    second_moment_max: Vec<Tensor>,
    beta1: Tensor,
    beta2: Tensor,
    one_minus_beta1: Tensor,
    one_minus_beta2: Tensor,
    epsilon: Tensor,
}

impl AdamW {
    /// Fresh state: zero moments and step counts.
    ///
    /// # Errors
    /// Invalid settings as in [`Self::from_parts`], or non-F32 parameters (`Dtype`).
    pub fn new(settings: AdamWSettings, parameters: &[Tensor]) -> Result<Self, TensorError> {
        let maximum = if settings.amsgrad {
            zeros_like(parameters)?
        } else {
            Vec::new()
        };

        Self::from_parts(
            settings,
            vec![0; parameters.len()],
            [zeros_like(parameters)?, zeros_like(parameters)?, maximum],
        )
    }

    /// Rebuilds an optimizer from saved state: step counts and
    /// `[first moment, second moment, second moment maximum]` (the last empty without AMSGrad).
    ///
    /// # Errors
    /// Negative or NaN learning rate/epsilon/decay, betas outside `[0, 1)`, mismatched
    /// state counts/shapes (`Shape`), or non-F32 moments (`Dtype`). Nonnegative infinity
    /// is accepted for learning rate/epsilon/decay. Restored moments are detached.
    pub fn from_parts(
        settings: AdamWSettings,
        steps: Vec<u64>,
        moments: [Vec<Tensor>; 3],
    ) -> Result<Self, TensorError> {
        settings.check()?;

        let [mut first_moment, mut second_moment, mut second_moment_max] = moments;
        let maximum = if settings.amsgrad { steps.len() } else { 0 };

        if first_moment.len() != steps.len()
            || second_moment.len() != steps.len()
            || second_moment_max.len() != maximum
        {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "AdamW state needs {} first and second moments and {maximum} maxima, got {}, {} and {}",
                    steps.len(),
                    first_moment.len(),
                    second_moment.len(),
                    second_moment_max.len()
                ),
            ));
        }

        for (index, first) in first_moment.iter().enumerate() {
            check_f32(first, "first moment")?;
            check_f32(&second_moment[index], "second moment")?;
            check_state_shape(first, &second_moment[index])?;
            if settings.amsgrad {
                check_f32(&second_moment_max[index], "second moment maximum")?;
                check_state_shape(first, &second_moment_max[index])?;
            }
        }

        for moment in first_moment
            .iter_mut()
            .chain(&mut second_moment)
            .chain(&mut second_moment_max)
        {
            *moment = moment.detach();
        }

        Ok(Self {
            settings,
            steps,
            first_moment,
            second_moment,
            second_moment_max,
            beta1: Tensor::scalar(settings.beta1)?,
            beta2: Tensor::scalar(settings.beta2)?,
            one_minus_beta1: Tensor::scalar(1.0 - settings.beta1)?,
            one_minus_beta2: Tensor::scalar(1.0 - settings.beta2)?,
            epsilon: Tensor::scalar(settings.epsilon)?,
        })
    }

    #[inline]
    pub const fn settings(&self) -> AdamWSettings {
        self.settings
    }

    #[inline]
    pub fn steps(&self) -> &[u64] {
        &self.steps
    }

    #[inline]
    pub fn first_moment(&self) -> &[Tensor] {
        &self.first_moment
    }

    #[inline]
    pub fn second_moment(&self) -> &[Tensor] {
        &self.second_moment
    }

    #[inline]
    pub fn second_moment_max(&self) -> &[Tensor] {
        &self.second_moment_max
    }

    /// # Errors
    /// Refuses mismatched parameter/gradient/state metadata or a present gradient whose
    /// clock is `u64::MAX` (`Shape`) before changing any parameter, moment or clock.
    pub fn step(
        &mut self,
        parameters: &mut [Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), TensorError> {
        check_step(parameters, gradients, self.steps.len())?;

        for (index, (parameter, gradient)) in parameters.iter().zip(gradients).enumerate() {
            if gradient.is_none() {
                continue;
            }

            check_state_shape(parameter, &self.first_moment[index])?;
            if self.steps[index] == u64::MAX {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "AdamW step count exhausted",
                ));
            }
        }

        let _guard = no_grad();
        let settings = self.settings;

        for (index, (parameter, gradient)) in parameters.iter_mut().zip(gradients).enumerate() {
            let Some(gradient) = gradient else { continue };
            self.steps[index] += 1;

            // Step-dependent scalars are computed in F64 on the host and enter as rank-0 Tensors.
            let correction1 = 1.0 - beta_power(settings.beta1, self.steps[index]);
            let correction2 = 1.0 - beta_power(settings.beta2, self.steps[index]);

            if settings.weight_decay != 0.0 {
                let decay = Tensor::scalar(1.0 - settings.learning_rate * settings.weight_decay)?;
                parameter.mul_(&decay)?;
            }

            let first = &mut self.first_moment[index];
            first.mul_(&self.beta1)?;
            first.add_(&gradient.mul(&self.one_minus_beta1)?)?;

            let second = &mut self.second_moment[index];
            second.mul_(&self.beta2)?;
            second.add_(&gradient.square()?.mul(&self.one_minus_beta2)?)?;

            let second_used = if settings.amsgrad {
                let maximum = &mut self.second_moment_max[index];
                *maximum = maximum.maximum(second)?;
                &*maximum
            } else {
                &*second
            };

            let denominator = second_used
                .sqrt()?
                .div(&Tensor::scalar(correction2.sqrt() as f32)?)?
                .add(&self.epsilon)?;
            let step_size =
                Tensor::scalar((f64::from(settings.learning_rate) / correction1) as f32)?;

            parameter.sub_(
                &self.first_moment[index]
                    .div(&denominator)?
                    .mul(&step_size)?,
            )?;
        }

        Ok(())
    }
}

fn beta_power(beta: f32, count: u64) -> f64 {
    let beta = f64::from(beta);
    match i32::try_from(count) {
        Ok(count) => beta.powi(count),
        Err(_) => beta.powf(count as f64),
    }
}
