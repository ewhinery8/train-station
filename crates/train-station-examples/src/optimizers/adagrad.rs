use train_station::{ErrorKind, Tensor, TensorError, no_grad};

use crate::optimizers::{check_f32, check_step};

/// Adagrad with learning-rate decay, an initial accumulator and coupled weight decay.
///
/// Initialize `s = initial_accumulator_value` and each parameter's clock `t = 0`.
/// For a present gradient: `t += 1`; `g = gradient + weight_decay * p`; `s += g^2`;
/// `p -= (learning_rate / (1 + (t - 1) * lr_decay)) * g / (sqrt(s) + epsilon)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdagradSettings {
    pub learning_rate: f32,
    pub lr_decay: f32,
    pub initial_accumulator_value: f32,
    pub weight_decay: f32,
    pub epsilon: f32,
}

/// Adagrad optimizer state: the per-parameter step clocks and accumulators for
/// [`AdagradSettings`].
pub struct Adagrad {
    settings: AdagradSettings,
    steps: Vec<u64>,
    square_sum: Vec<Tensor>,
    learning_rate: Tensor,
    weight_decay: Tensor,
    epsilon: Tensor,
}

impl Adagrad {
    /// Creates untracked accumulators and zero per-parameter clocks.
    ///
    /// # Errors
    /// Negative or NaN numeric settings (`Shape`), or non-F32 parameters (`Dtype`).
    /// Nonnegative infinity is accepted, following LibTorch; results may be nonfinite.
    pub fn new(settings: AdagradSettings, parameters: &[Tensor]) -> Result<Self, TensorError> {
        for (name, value) in [
            ("learning rate", settings.learning_rate),
            ("learning-rate decay", settings.lr_decay),
            ("initial accumulator", settings.initial_accumulator_value),
            ("weight decay", settings.weight_decay),
            ("epsilon", settings.epsilon),
        ] {
            if value.is_nan() || value < 0.0 {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    format!("Adagrad needs nonnegative {name}, got {value}"),
                ));
            }
        }

        let square_sum = parameters
            .iter()
            .map(|parameter| {
                check_f32(parameter, "parameter")?;
                Tensor::full(parameter.shape(), settings.initial_accumulator_value)
            })
            .collect::<Result<_, _>>()?;

        Ok(Self {
            settings,
            steps: vec![0; parameters.len()],
            square_sum,
            learning_rate: Tensor::scalar(settings.learning_rate)?,
            weight_decay: Tensor::scalar(settings.weight_decay)?,
            epsilon: Tensor::scalar(settings.epsilon)?,
        })
    }

    #[inline]
    pub const fn settings(&self) -> AdagradSettings {
        self.settings
    }

    #[inline]
    pub const fn steps(&self) -> &[u64] {
        self.steps.as_slice()
    }

    #[inline]
    pub const fn square_sum(&self) -> &[Tensor] {
        self.square_sum.as_slice()
    }

    pub fn step(
        &mut self,
        parameters: &mut [Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), TensorError> {
        check_step(parameters, gradients, self.square_sum.len())?;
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

            let sum = &mut self.square_sum[index];
            sum.add_(&gradient.square()?)?;
            let denominator = sum.sqrt()?.add(&self.epsilon)?;

            let decayed_rate;
            let learning_rate = if self.settings.lr_decay != 0.0 {
                // LibTorch computes the clock-dependent rate in double precision.
                let rate = f64::from(self.settings.learning_rate)
                    / (1.0 + self.steps[index] as f64 * f64::from(self.settings.lr_decay));
                decayed_rate = Tensor::scalar(rate as f32)?;
                &decayed_rate
            } else {
                &self.learning_rate
            };

            parameter.sub_(&gradient.div(&denominator)?.mul(learning_rate)?)?;
            self.steps[index] += 1;
        }

        Ok(())
    }
}
