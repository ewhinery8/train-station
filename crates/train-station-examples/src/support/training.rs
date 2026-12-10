//! The linear-regression training state the checkpoint tests share: one MSE + AdamW update
//! per call. The state is a plain struct the application owns; a checkpoint is a list of its
//! fields.
use train_station::{ErrorKind, GeneratorState, Tensor, TensorError};

use crate::losses::mse_loss;
use crate::model::{DATA_SEED, FEATURES, LinearModel, Normalization, Task};
use crate::optimizers::{AdamW, AdamWSettings, gradients_of, zero_gradients};

/// Everything a training run owns and a full checkpoint must restore.
pub struct TrainingState {
    /// Completed updates.
    pub step: u64,
    pub batch: usize,
    pub model: LinearModel,
    pub optimizer: AdamW,
    pub normalization: Normalization,
    /// Key of the next training batch; advanced by `batch * 4` samples per update.
    pub generator: GeneratorState,
    pub task: Task,
}

impl TrainingState {
    /// Seeded initial state for a run with `batch` samples per update.
    pub fn initial(batch: usize, learning_rate: f32) -> Result<Self, TensorError> {
        let model = LinearModel::initialized()?;
        let settings = AdamWSettings {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            amsgrad: false,
        };
        Ok(Self {
            step: 0,
            batch,
            optimizer: AdamW::new(settings, &model.parameters)?,
            model,
            normalization: Normalization::calibrate()?,
            generator: GeneratorState::new(DATA_SEED).with_counter(0),
            task: Task::new()?,
        })
    }

    /// Zero model, zero optimizer state, identity normalization and key zero: what a restore
    /// overwrites completely.
    pub fn blank(batch: usize) -> Result<Self, TensorError> {
        let model = LinearModel::blank()?;
        let settings = AdamWSettings {
            learning_rate: 0.0,
            beta1: 0.0,
            beta2: 0.0,
            epsilon: 1.0,
            weight_decay: 0.0,
            amsgrad: false,
        };
        Ok(Self {
            step: 0,
            batch,
            optimizer: AdamW::new(settings, &model.parameters)?,
            model,
            normalization: Normalization::identity()?,
            generator: GeneratorState::new(0).with_counter(0),
            task: Task::new()?,
        })
    }

    /// One complete update; afterwards the state is at a checkpointable boundary.
    ///
    /// The graph exists only inside this call: `backward` consumes it and the returned loss
    /// is detached, so a long run keeps no history alive. Returns the loss as a rank-0 Tensor;
    /// the caller decides when to observe it.
    ///
    /// # Errors
    /// `batch` is zero ([`ErrorKind::Shape`]): the mean of no samples is NaN and would be
    /// stepped into the optimizer. Nothing is modified.
    pub fn update(&mut self) -> Result<Tensor, TensorError> {
        if self.batch == 0 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "a training update needs at least one sample",
            ));
        }

        let (inputs, targets) = self.task.batch(self.generator, self.batch)?;
        self.generator = self.generator.advance((self.batch * FEATURES) as u64)?;

        let prediction = self.model.forward(&self.normalization.apply(&inputs)?)?;
        let loss = mse_loss(&prediction, &targets)?;
        loss.backward()?;

        let gradients = gradients_of(&self.model.parameters);
        self.optimizer
            .step(&mut self.model.parameters, &gradients)?;
        zero_gradients(&self.model.parameters)?;
        self.step += 1;

        Ok(loss.detach())
    }
}
