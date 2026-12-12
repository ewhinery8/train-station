//! The tiny regression problem the checkpoint tests share: a linear model
//! over four features, per-feature standardization and a fixed noiseless target function.
//!
//! Shapes: inputs `[batch, 4]`, weight `[4, 1]`, bias `[1]`, predictions and targets `[batch, 1]`.
use train_station::{Distribution, GeneratorState, ReduceOptions, Tensor, TensorError};

pub const FEATURES: usize = 4;
pub const OUTPUTS: usize = 1;
/// Parameter names in the order of [`LinearModel::parameters`].
pub const PARAMETER_NAMES: [&str; 2] = ["weight", "bias"];

const TRUE_WEIGHT: [f32; FEATURES] = [1.5, -2.0, 0.5, 3.0];
const TRUE_BIAS: f32 = 0.25;
const FEATURE_MEAN: f32 = 2.0;
const FEATURE_SCALE: f32 = 3.0;
const CALIBRATION_SAMPLES: usize = 256;
const CALIBRATION_SEED: u64 = 7;
const INITIALIZATION_SEED: u64 = 11;
/// Seed of the training batches; its counter is part of every training checkpoint.
pub const DATA_SEED: u64 = 20_261_028;

fn feature_distribution() -> Distribution {
    Distribution::normal(f64::from(FEATURE_MEAN), f64::from(FEATURE_SCALE))
}

/// `y = x · weight + bias` with fixed weights: the function the model should learn.
pub struct Task {
    weight: Tensor,
    bias: Tensor,
}

impl Task {
    pub fn new() -> Result<Self, TensorError> {
        Ok(Self {
            weight: Tensor::from_slice(&TRUE_WEIGHT)?.reshape(&[FEATURES, OUTPUTS])?,
            bias: Tensor::scalar(TRUE_BIAS)?,
        })
    }

    pub fn target(&self, inputs: &Tensor) -> Result<Tensor, TensorError> {
        inputs.matmul(&self.weight)?.add(&self.bias)
    }

    /// `[size, 4]` inputs drawn at `generator` (rows are consecutive samples of its stream)
    /// and their `[size, 1]` targets. Take the key with `take(&[size, FEATURES])`.
    pub fn batch(
        &self,
        generator: GeneratorState,
        size: usize,
    ) -> Result<(Tensor, Tensor), TensorError> {
        let inputs = Tensor::normal(&[size, FEATURES], generator, feature_distribution())?;
        let targets = self.target(&inputs)?;
        Ok((inputs, targets))
    }
}

/// Per-feature standardization state: `(x - mean) / std`, both `[4]`. Training and inference
/// must use the same values, so both artifacts carry them.
pub struct Normalization {
    pub mean: Tensor,
    pub std: Tensor,
}

impl Normalization {
    /// The identity transform (`mean = 0`, `std = 1`).
    pub fn identity() -> Result<Self, TensorError> {
        Ok(Self {
            mean: Tensor::zeros(&[FEATURES])?,
            std: Tensor::ones(&[FEATURES])?,
        })
    }

    /// Statistics of a fixed calibration batch: column mean and population standard deviation.
    pub fn calibrate() -> Result<Self, TensorError> {
        let key = GeneratorState::new(CALIBRATION_SEED).with_counter(0);
        let samples = Tensor::normal(
            &[CALIBRATION_SAMPLES, FEATURES],
            key,
            feature_distribution(),
        )?;

        let columns = ReduceOptions::new(vec![0isize], false);
        let mean = samples.mean_dims(&columns)?;
        let variance = samples.sub(&mean)?.square()?.mean_dims(&columns)?;
        let std = variance.add(&Tensor::scalar(1e-6f32)?)?.sqrt()?;
        Ok(Self { mean, std })
    }

    pub fn apply(&self, inputs: &Tensor) -> Result<Tensor, TensorError> {
        inputs.sub(&self.mean)?.div(&self.std)
    }
}

/// `weight [4, 1]` and `bias [1]`, owned as plain Tensors.
pub struct LinearModel {
    pub parameters: [Tensor; 2],
}

impl LinearModel {
    /// Seeded small random weights and zero bias, as trainable leaves.
    pub fn initialized() -> Result<Self, TensorError> {
        let key = GeneratorState::new(INITIALIZATION_SEED).with_counter(0);
        let weight = Tensor::normal(&[FEATURES, OUTPUTS], key, Distribution::normal(0.0, 0.1))?;
        Self::from_tensors(weight, Tensor::zeros(&[OUTPUTS])?)?.with_gradients()
    }

    /// All-zero trainable leaves, the neutral target of a restore.
    pub fn blank() -> Result<Self, TensorError> {
        Self::from_tensors(
            Tensor::zeros(&[FEATURES, OUTPUTS])?,
            Tensor::zeros(&[OUTPUTS])?,
        )?
        .with_gradients()
    }

    /// Wraps the tensors as given (untracked when freshly loaded).
    pub fn from_tensors(weight: Tensor, bias: Tensor) -> Result<Self, TensorError> {
        Ok(Self {
            parameters: [weight, bias],
        })
    }

    /// Marks each parameter a trainable leaf. A clone would share the original's leaf; loaded
    /// tensors are new values, so this creates new leaves.
    pub fn with_gradients(self) -> Result<Self, TensorError> {
        let [weight, bias] = self.parameters;
        Ok(Self {
            parameters: [weight.requires_grad(true)?, bias.requires_grad(true)?],
        })
    }

    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.parameters[0]
    }

    #[inline]
    pub fn bias(&self) -> &Tensor {
        &self.parameters[1]
    }

    /// `inputs [batch, 4] -> [batch, 1]`.
    pub fn forward(&self, inputs: &Tensor) -> Result<Tensor, TensorError> {
        inputs.matmul(self.weight())?.add(self.bias())
    }
}
