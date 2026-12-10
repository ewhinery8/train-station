//! One supervised training run of any [`Architecture`], written the way an application writes
//! it: a plain struct that owns every state a checkpoint must keep. The model's values live in a
//! [`Parameters`] (parameters and buffers), the optimizer holds its moments and step counts, the
//! random key says which batch comes next, and two counters record the progress. Gradients live
//! in the parameters themselves, between `backward` and the update that clears them.
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::data::{Stream, accuracy, bits};
use crate::layers::Mode;
use crate::losses::cross_entropy;
use crate::models::{Architecture, Model};
use crate::optimizers::{AdamW, AdamWSettings};
use crate::store::{Builder, Initializer, Parameters};

const SETTINGS: AdamWSettings = AdamWSettings {
    learning_rate: 0.02,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1e-8,
    weight_decay: 0.01,
    amsgrad: false,
};
const BATCH: usize = 16;
const BATCH_SEED: u64 = 21;
const HELD_OUT_SEED: u64 = 99;
/// Batches whose gradients add up before one optimizer update.
pub const MICRO_BATCHES: usize = 2;
/// Optimizer updates in one epoch.
pub const STEPS_PER_EPOCH: u64 = 20;

/// Everything one training run owns: model values, optimizer state, random key and counters.
pub struct Run {
    pub architecture: Architecture,
    pub model: Model,
    pub store: Parameters,
    pub optimizer: AdamW,
    /// The key of the next batch; every draw advances it.
    pub stream: Stream,
    /// Completed epochs.
    pub epoch: u64,
    /// Completed optimizer updates.
    pub step: u64,
}

impl Run {
    /// A new run at epoch zero: random initial values, or zeros that a load will overwrite.
    pub fn new(architecture: Architecture, init: Initializer) -> Result<Self, ExampleError> {
        let mut builder = Builder::new(init);
        let model = Model::new(architecture, &mut builder)?;
        let store = builder.finish();
        Ok(Self {
            architecture,
            model,
            optimizer: AdamW::new(SETTINGS, store.parameters())?,
            store,
            stream: Stream::new(BATCH_SEED),
            epoch: 0,
            step: 0,
        })
    }

    /// Forward and backward on the next batch; the gradients add to those already stored in the
    /// parameters. The loss is scaled so the gradients of a whole update average.
    pub fn accumulate(&mut self) -> Result<(), ExampleError> {
        let (inputs, labels) = self.architecture.samples(&mut self.stream, BATCH)?;
        let logits = self
            .model
            .forward(&mut self.store, (&inputs, Mode::Train))?;
        let loss = cross_entropy(&logits, &labels)?;
        loss.mul_scalar(1.0 / MICRO_BATCHES as f32)?.backward()?;
        Ok(())
    }

    /// One optimizer update from the accumulated gradients, which it then clears.
    pub fn update(&mut self) -> Result<(), ExampleError> {
        let gradients = self.store.gradients();
        self.optimizer
            .step(self.store.parameters_mut(), &gradients)?;
        self.store.zero_gradients()?;
        self.step += 1;
        Ok(())
    }

    /// Trains whole epochs until `epoch` have been completed.
    pub fn train_until(&mut self, epoch: u64) -> Result<(), ExampleError> {
        while self.epoch < epoch {
            for _ in 0..STEPS_PER_EPOCH {
                for _ in 0..MICRO_BATCHES {
                    self.accumulate()?;
                }
                self.update()?;
            }
            self.epoch += 1;
        }
        Ok(())
    }

    /// The gradients of every parameter, or none when no update is half accumulated.
    pub fn accumulated(&self) -> Vec<Tensor> {
        let gradients = self.store.gradients();
        gradients
            .into_iter()
            .collect::<Option<_>>()
            .unwrap_or_default()
    }

    /// Logits and accuracy on a fixed held-out batch, using the running statistics. Nothing in
    /// the run changes.
    pub fn predict(&mut self) -> Result<(Tensor, f32), TensorError> {
        let mut stream = Stream::new(HELD_OUT_SEED);
        let (inputs, labels) = self.architecture.samples(&mut stream, 64)?;
        let logits = self
            .model
            .forward(&mut self.store, (&inputs, Mode::Inference))?;
        let accuracy = accuracy(&logits, &labels)?;
        Ok((logits, accuracy))
    }

    /// Every checkpointed value as exact bits, to compare two runs.
    pub fn fingerprint(&self) -> Result<Vec<u64>, TensorError> {
        let key = self.stream.key();
        let mut words = vec![self.epoch, self.step, key.seed(), key.counter()];
        words.extend(self.optimizer.steps());

        let mut tensors: Vec<&Tensor> = self
            .store
            .entries()
            .into_iter()
            .map(|(_, tensor)| tensor)
            .collect();
        tensors.extend(self.optimizer.first_moment());
        tensors.extend(self.optimizer.second_moment());
        for tensor in tensors {
            words.extend(bits(tensor)?.into_iter().map(u64::from));
        }
        Ok(words)
    }
}
