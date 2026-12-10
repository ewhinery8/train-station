//! AdamW from public Tensor operations, with bias correction, decoupled weight decay and
//! global-norm clipping. Parameters are F32, F64 or BF16.

use train_station::{
    BF16_DTYPE, ErrorKind, F32_DTYPE, F64_DTYPE, NormOptions, Tensor, TensorError, no_grad,
};

/// Added to the global norm before dividing, so a zero norm does not divide by zero.
const NORM_OFFSET: f64 = 1.0e-6;

/// AdamW with bias correction, decoupled weight decay and global-norm clipping.
///
/// A present gradient drops non-finite elements, then scales by
/// `min(1, max_norm / (global_norm + 1e-6))`. A non-finite global norm scales by zero.
/// The global norm is the 2-norm of the per-parameter 2-norms. The parameter update is
///
/// `p *= 1 - lr * wd`; `m = beta1 * m + (1 - beta1) * g`;
/// `v = beta2 * v + (1 - beta2) * g^2`;
/// `p -= (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)`.
///
/// The step runs under `no_grad`, writes the clipped gradient onto the leaf, then clears it.
/// An absent gradient skips that parameter: no moment update, no decay and no step-count change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClippedAdamWSettings {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub max_norm: f64,
}

impl ClippedAdamWSettings {
    fn check(self) -> Result<(), TensorError> {
        let nonnegative = [
            ("learning rate", self.learning_rate),
            ("epsilon", self.epsilon),
            ("weight decay", self.weight_decay),
            ("max norm", self.max_norm),
        ];
        for (name, value) in nonnegative {
            if value.is_nan() || value < 0.0 {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    format!("clipped AdamW needs a nonnegative {name}, got {value}"),
                ));
            }
        }

        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "clipped AdamW betas must lie in [0, 1), got {} and {}",
                    self.beta1, self.beta2
                ),
            ));
        }

        Ok(())
    }
}

/// One present gradient and the parameter it updates.
struct ParameterStep<'a> {
    index: usize,
    parameter: &'a mut Tensor,
    gradient: &'a Tensor,
}

/// Per-parameter moments for [`ClippedAdamWSettings`].
pub struct ClippedAdamW {
    settings: ClippedAdamWSettings,
    steps: Vec<u64>,
    first_moment: Vec<Tensor>,
    second_moment: Vec<Tensor>,
}

impl ClippedAdamW {
    /// Zero moments and step counts, one pair per parameter.
    ///
    /// # Errors
    ///
    /// Invalid settings (`Shape`), a parameter that is not F32, F64 or BF16, or parameters
    /// that do not all share one dtype (`Dtype`).
    pub fn new(settings: ClippedAdamWSettings, parameters: &[Tensor]) -> Result<Self, TensorError> {
        settings.check()?;
        same_float(parameters)?;
        Ok(Self {
            settings,
            steps: vec![0; parameters.len()],
            first_moment: zeros_like(parameters)?,
            second_moment: zeros_like(parameters)?,
        })
    }

    #[inline]
    pub const fn settings(&self) -> ClippedAdamWSettings {
        self.settings
    }

    #[inline]
    pub const fn steps(&self) -> &[u64] {
        self.steps.as_slice()
    }

    #[inline]
    pub const fn first_moment(&self) -> &[Tensor] {
        self.first_moment.as_slice()
    }

    #[inline]
    pub const fn second_moment(&self) -> &[Tensor] {
        self.second_moment.as_slice()
    }

    /// One clipped AdamW step. Reads each leaf's published gradient.
    ///
    /// # Errors
    ///
    /// Mismatched counts, a parameter that is not a tracked leaf, a present gradient whose
    /// dtype or shape disagrees with its parameter, a moment whose shape disagrees, or a
    /// step count that is already `u64::MAX` (`Shape`, `Dtype` or `Gradient`). A refusal
    /// changes no parameter, moment, published gradient or step count.
    pub fn step(&mut self, parameters: &mut [Tensor]) -> Result<(), TensorError> {
        let _guard = no_grad();
        self.prepare(parameters)?;

        let mut gradients = Vec::with_capacity(parameters.len());
        for parameter in parameters.iter() {
            let gradient = match parameter.grad() {
                Some(gradient) => Some(finite_elements(&gradient)?),
                None => None,
            };
            gradients.push(gradient);
        }

        clip_global_norm(&mut gradients, self.settings.max_norm)?;

        for (index, (parameter, gradient)) in parameters.iter_mut().zip(gradients).enumerate() {
            let Some(gradient) = gradient else {
                continue;
            };
            parameter.set_grad(Some(gradient.clone()))?;

            self.apply_update(ParameterStep {
                index,
                parameter,
                gradient: &gradient,
            })?;

            parameter.zero_grad()?;
        }

        Ok(())
    }

    fn prepare(&self, parameters: &[Tensor]) -> Result<(), TensorError> {
        if parameters.len() != self.steps.len() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                format!(
                    "a clipped AdamW step needs one parameter per state slot, got {} parameters and {} slots",
                    parameters.len(),
                    self.steps.len()
                ),
            ));
        }

        same_float(parameters)?;
        for (index, parameter) in parameters.iter().enumerate() {
            if !parameter.tracks_grad() || !parameter.is_leaf() {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "clipped AdamW steps tracked leaves",
                ));
            }

            let Some(gradient) = parameter.grad() else {
                continue;
            };

            if gradient.dtype() != parameter.dtype() {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    format!("gradient {index} does not match its parameter dtype"),
                ));
            }

            if gradient.shape() != parameter.shape() {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    format!("gradient {index} does not match its parameter shape"),
                ));
            }

            super::check_state_shape(parameter, &self.first_moment[index])?;
            super::check_state_shape(parameter, &self.second_moment[index])?;

            if self.steps[index] == u64::MAX {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "clipped AdamW step count exhausted",
                ));
            }
        }

        Ok(())
    }

    fn apply_update(&mut self, step: ParameterStep<'_>) -> Result<(), TensorError> {
        let ParameterStep {
            index,
            parameter,
            gradient,
        } = step;

        self.steps[index] += 1;
        let count = self.steps[index];
        let settings = self.settings;

        let correction1 = 1.0 - power(settings.beta1, count);
        let correction2 = 1.0 - power(settings.beta2, count);

        if settings.weight_decay != 0.0 {
            *parameter *= 1.0 - settings.learning_rate * settings.weight_decay;
        }

        self.first_moment[index].lerp_(gradient, 1.0 - settings.beta1)?;
        let second = &mut self.second_moment[index];
        *second *= settings.beta2;
        second.addcmul_scaled_(gradient, gradient, 1.0 - settings.beta2)?;

        let mut denom = self.second_moment[index].sqrt()?;
        denom /= correction2.sqrt();
        denom += settings.epsilon;
        let step = -settings.learning_rate / correction1;
        parameter.addcdiv_scaled_(&self.first_moment[index], &denom, step)?;
        Ok(())
    }
}

fn power(base: f64, count: u64) -> f64 {
    match i32::try_from(count) {
        Ok(count) => base.powi(count),
        Err(_) => base.powf(count as f64),
    }
}

fn same_float(parameters: &[Tensor]) -> Result<(), TensorError> {
    let Some(first) = parameters.first() else {
        return Ok(());
    };

    ensure_float(first)?;
    for parameter in parameters.iter().skip(1) {
        ensure_float(parameter)?;
        if parameter.dtype() != first.dtype() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "clipped AdamW parameters share one dtype",
            ));
        }
    }

    Ok(())
}

fn ensure_float(tensor: &Tensor) -> Result<(), TensorError> {
    let dtype = *tensor.dtype();
    if dtype == F32_DTYPE || dtype == F64_DTYPE || dtype == BF16_DTYPE {
        return Ok(());
    }
    Err(TensorError::new(
        ErrorKind::Dtype,
        format!("clipped AdamW keeps F32, F64 or BF16 parameters, got {dtype:?}"),
    ))
}

fn zeros_like(parameters: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
    parameters.iter().map(Tensor::zeros_like).collect()
}

/// Non-finite elements become zero. Finite elements keep their stored bits.
fn finite_elements(gradient: &Tensor) -> Result<Tensor, TensorError> {
    let finite = gradient.isfinite()?;
    let zeros = gradient.zeros_like()?;
    gradient.where_cond(&finite, &zeros)
}

fn clip_global_norm(gradients: &mut [Option<Tensor>], max_norm: f64) -> Result<(), TensorError> {
    let Some(norm) = total_norm(gradients)? else {
        return Ok(());
    };
    let coef = coefficient(norm, max_norm)?;

    for slot in gradients.iter_mut() {
        let Some(gradient) = slot.take() else {
            continue;
        };
        *slot = Some(scale(&gradient, &coef)?);
    }

    Ok(())
}

fn total_norm(gradients: &[Option<Tensor>]) -> Result<Option<Tensor>, TensorError> {
    let mut squares: Option<Tensor> = None;
    for gradient in gradients.iter().flatten() {
        let norm = gradient.norm_dims(&NormOptions::new(2.0, None, false))?;
        squares = Some(match squares {
            Some(mut sum) => {
                sum.addcmul_(&norm, &norm)?;
                sum
            }
            None => {
                let mut sum = norm.zeros_like()?;
                sum.addcmul_(&norm, &norm)?;
                sum
            }
        });
    }

    match squares {
        Some(sum) => Ok(Some(sum.sqrt()?)),
        None => Ok(None),
    }
}

fn coefficient(total_norm: Tensor, max_norm: f64) -> Result<Tensor, TensorError> {
    let finite = total_norm.isfinite()?;
    let mut denom = total_norm;
    denom += NORM_OFFSET;

    let mut coef = denom.zeros_like()?;
    let ones = denom.ones_like()?;
    coef.addcdiv_scaled_(&ones, &denom, max_norm)?;
    coef.clamp_(0.0_f64, 1.0_f64)?;

    let zero = coef.zeros_like()?;
    coef.where_cond(&finite, &zero)
}

/// `sign(x) * (|x| * coef)`. A unit coefficient reproduces a finite `x`.
fn scale(gradient: &Tensor, coef: &Tensor) -> Result<Tensor, TensorError> {
    let direction = gradient.sign()?;
    let mut negated = gradient.zeros_like()?;
    negated.copy_(gradient)?;
    negated *= -1.0;
    let magnitude = gradient.maximum(&negated)?;
    let mut broadcast = gradient.empty_like()?;
    broadcast.copy_(coef)?;
    let mut scaled_magnitude = magnitude.zeros_like()?;
    scaled_magnitude.addcmul_(&magnitude, &broadcast)?;
    let mut scaled = gradient.zeros_like()?;
    scaled.addcmul_(&direction, &scaled_magnitude)?;
    Ok(scaled)
}
