use train_station::{ErrorKind, Tensor, TensorError, no_grad};

use crate::optimizers::{check_step, zeros_like};

/// RMSProp with coupled weight decay, optional momentum and centered normalization.
///
/// `g = gradient + weight_decay * p`; `s = alpha * s + (1 - alpha) * g^2`.
/// Centered: `m = alpha * m + (1 - alpha) * g`; denominator `sqrt(s - m^2) + eps`.
/// Otherwise the denominator is `sqrt(s) + eps`. Momentum accumulates `g / denominator`
/// before subtracting the learning-rate-scaled direction from the parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsPropSettings {
    pub learning_rate: f32,
    pub alpha: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
    pub momentum: f32,
    pub centered: bool,
}

/// RMSProp optimizer state: the square-average, optional momentum and centered buffers for
/// [`RmsPropSettings`].
pub struct RmsProp {
    settings: RmsPropSettings,
    steps: Vec<u64>,
    square_average: Vec<Tensor>,
    gradient_average: Vec<Tensor>,
    momentum_buffer: Vec<Tensor>,
    learning_rate: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    epsilon: Tensor,
    weight_decay: Tensor,
    momentum: Tensor,
}

impl RmsProp {
    /// Creates zero, untracked state. Disabled optional state lists are empty.
    ///
    /// # Errors
    /// Negative or NaN numeric settings (`Shape`), or non-F32 parameters (`Dtype`).
    /// Like LibTorch, alpha above one and nonnegative infinity are accepted.
    pub fn new(settings: RmsPropSettings, parameters: &[Tensor]) -> Result<Self, TensorError> {
        for (name, value) in [
            ("learning rate", settings.learning_rate),
            ("alpha", settings.alpha),
            ("epsilon", settings.epsilon),
            ("weight decay", settings.weight_decay),
            ("momentum", settings.momentum),
        ] {
            if value.is_nan() || value < 0.0 {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    format!("RMSProp needs nonnegative {name}, got {value}"),
                ));
            }
        }

        Ok(Self {
            settings,
            steps: vec![0; parameters.len()],
            square_average: zeros_like(parameters)?,
            gradient_average: if settings.centered {
                zeros_like(parameters)?
            } else {
                Vec::new()
            },
            momentum_buffer: if settings.momentum > 0.0 {
                zeros_like(parameters)?
            } else {
                Vec::new()
            },
            learning_rate: Tensor::scalar(settings.learning_rate)?,
            alpha: Tensor::scalar(settings.alpha)?,
            one_minus_alpha: Tensor::scalar(1.0 - settings.alpha)?,
            epsilon: Tensor::scalar(settings.epsilon)?,
            weight_decay: Tensor::scalar(settings.weight_decay)?,
            momentum: Tensor::scalar(settings.momentum)?,
        })
    }

    #[inline]
    pub const fn settings(&self) -> RmsPropSettings {
        self.settings
    }

    #[inline]
    pub const fn steps(&self) -> &[u64] {
        self.steps.as_slice()
    }

    #[inline]
    pub const fn square_average(&self) -> &[Tensor] {
        self.square_average.as_slice()
    }

    #[inline]
    pub const fn gradient_average(&self) -> &[Tensor] {
        self.gradient_average.as_slice()
    }

    #[inline]
    pub const fn momentum_buffer(&self) -> &[Tensor] {
        self.momentum_buffer.as_slice()
    }

    pub fn step(
        &mut self,
        parameters: &mut [Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), TensorError> {
        check_step(parameters, gradients, self.square_average.len())?;
        let _guard = no_grad();

        for (index, (parameter, gradient)) in parameters.iter_mut().zip(gradients).enumerate() {
            let Some(gradient) = gradient else { continue };
            let decayed;
            let gradient = if self.settings.weight_decay != 0.0 {
                decayed = gradient.add(&parameter.mul(&self.weight_decay)?)?;
                &decayed
            } else {
                gradient
            };

            let average = &mut self.square_average[index];
            average.mul_(&self.alpha)?;
            average.add_(&gradient.square()?.mul(&self.one_minus_alpha)?)?;

            let centered;
            let variance = if self.settings.centered {
                let mean = &mut self.gradient_average[index];
                mean.mul_(&self.alpha)?;
                mean.add_(&gradient.mul(&self.one_minus_alpha)?)?;
                centered = average.sub(&mean.square()?)?;
                &centered
            } else {
                &*average
            };

            let denominator = variance.sqrt()?.add(&self.epsilon)?;
            let normalized = gradient.div(&denominator)?;

            let direction = if self.settings.momentum > 0.0 {
                let buffer = &mut self.momentum_buffer[index];
                buffer.mul_(&self.momentum)?;
                buffer.add_(&normalized)?;
                &*buffer
            } else {
                &normalized
            };

            parameter.sub_(&direction.mul(&self.learning_rate)?)?;
            self.steps[index] += 1;
        }

        Ok(())
    }
}
