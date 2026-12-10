//! MLP geometry, optimizer selection and wire encoding.
use train_station_examples::layers::Activation;
use train_station_examples::optimizers::{AdagradSettings, AdamWSettings, RmsPropSettings};

use crate::ValidationError;
use crate::ml_workload::spec::{
    ADAGRAD_CLOCK_OFFSET, AMSGRAD, Cursor, KIND_MLP, KIND_MLP_BATCH_SCHEDULE, MLP_FLAGS,
    OPTIMIZER_ADAGRAD, OPTIMIZER_ADAMW, OPTIMIZER_RMSPROP, SKIP_ZERO_GRAD, UNUSED_LENGTH,
    UNUSED_PARAMETER, ZERO_GATE, push_f32,
};

/// Optimizer of a mean-squared-error MLP workload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MlpOptimizer {
    AdamW(AdamWSettings),
    RmsProp(RmsPropSettings),
    Adagrad(AdagradSettings),
}

impl MlpOptimizer {
    /// Returns the epsilon of the selected optimizer.
    #[inline]
    pub const fn epsilon(self) -> f32 {
        match self {
            Self::AdamW(settings) => settings.epsilon,
            Self::RmsProp(settings) => settings.epsilon,
            Self::Adagrad(settings) => settings.epsilon,
        }
    }
}

/// Two-layer perceptron `[in, hidden, out]` on mean squared error.
#[derive(Clone, Debug, PartialEq)]
pub struct MlpSpec {
    pub widths: [usize; 3],
    pub activation: Activation,
    /// One batch per update, or two microbatches whose losses are weighted `rows / total`.
    pub batches: Vec<usize>,
    /// One batch per update. Empty for the repeated microbatch form in `batches`.
    pub update_batches: Vec<usize>,
    pub settings: MlpOptimizer,
    /// An extra parameter that never reaches the loss (its gradient is absent, not zero).
    pub unused_parameter: bool,
    /// Extra parameter with unit gradients on updates 1/2 and present zero gradients after.
    pub zero_gate: bool,
    /// Skip clearing gradients after the second update, so the third accumulates onto them.
    pub skip_zero_grad: bool,
    /// Reference-only fault: start every Adagrad parameter clock at one.
    pub adagrad_clock_offset: bool,
}

impl MlpSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        let settings = self.settings;
        let mut flags = 0;

        let (optimizer, options) = match settings {
            MlpOptimizer::AdamW(settings) => {
                flags |= AMSGRAD * u32::from(settings.amsgrad);
                (
                    OPTIMIZER_ADAMW,
                    [
                        settings.learning_rate,
                        settings.beta1,
                        settings.beta2,
                        settings.epsilon,
                        settings.weight_decay,
                    ],
                )
            }
            MlpOptimizer::RmsProp(settings) => {
                flags |= AMSGRAD * u32::from(settings.centered);
                (
                    OPTIMIZER_RMSPROP,
                    [
                        settings.learning_rate,
                        settings.alpha,
                        settings.momentum,
                        settings.epsilon,
                        settings.weight_decay,
                    ],
                )
            }
            MlpOptimizer::Adagrad(settings) => (
                OPTIMIZER_ADAGRAD,
                [
                    settings.learning_rate,
                    settings.lr_decay,
                    settings.initial_accumulator_value,
                    settings.epsilon,
                    settings.weight_decay,
                ],
            ),
        };

        flags |= ADAGRAD_CLOCK_OFFSET * u32::from(self.adagrad_clock_offset);
        flags |= SKIP_ZERO_GRAD * u32::from(self.skip_zero_grad);
        flags |= UNUSED_PARAMETER * u32::from(self.unused_parameter);
        flags |= ZERO_GATE * u32::from(self.zero_gate);

        let activation = u32::from(self.activation == Activation::Gelu);
        let [input, hidden, output] = self.widths.map(|width| width as u32);
        let first = self.batches.first().copied().unwrap_or(0) as u32;
        let second = self.batches.get(1).map_or(0, |rows| *rows as u32);

        let mut tail = vec![input, hidden, output, activation, first, second];
        push_f32(&mut tail, &options);

        let kind = if self.update_batches.is_empty() {
            KIND_MLP
        } else {
            tail.extend(self.update_batches.iter().map(|rows| *rows as u32));
            KIND_MLP_BATCH_SCHEDULE
        };

        (kind, optimizer, flags, tail)
    }

    /// Microbatch rows consumed by this update.
    #[inline]
    pub fn batches_at(&self, step: usize) -> &[usize] {
        if self.update_batches.is_empty() {
            &self.batches
        } else {
            std::slice::from_ref(&self.update_batches[step])
        }
    }

    #[inline]
    pub(super) fn data_offset(&self, step: usize) -> usize {
        step * 2
            * if self.update_batches.is_empty() {
                self.batches.len()
            } else {
                1
            }
    }

    pub(super) fn validate_batches(&self, steps: usize) -> Result<(), ValidationError> {
        let valid = if self.update_batches.is_empty() {
            (1..=2).contains(&self.batches.len()) && !self.batches.contains(&0)
        } else {
            self.batches.is_empty()
                && self.update_batches.len() == steps
                && !self.update_batches.contains(&0)
        };

        if !valid {
            return Err(ValidationError::setup(
                "MLP needs repeated microbatches or one positive batch per update",
            ));
        }

        Ok(())
    }

    /// Name and shape of every store entry, in `Parameters::entries` order.
    pub fn parameter_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let [input, hidden, output] = self.widths;

        let mut shapes = vec![
            ("net.0.weight".to_owned(), vec![hidden, input]),
            ("net.0.bias".to_owned(), vec![hidden]),
            ("net.1.weight".to_owned(), vec![output, hidden]),
            ("net.1.bias".to_owned(), vec![output]),
        ];

        if self.unused_parameter {
            shapes.push(("unused".to_owned(), vec![UNUSED_LENGTH]));
        }

        if self.zero_gate {
            shapes.push(("gate".to_owned(), vec![UNUSED_LENGTH]));
        }

        shapes
    }

    pub(super) fn decode(
        cursor: &mut Cursor<'_>,
        (flags, optimizer): (u32, u32),
        schedule_steps: Option<usize>,
    ) -> Result<Self, ValidationError> {
        if flags & !MLP_FLAGS != 0
            || (optimizer != OPTIMIZER_ADAGRAD && flags & ADAGRAD_CLOCK_OFFSET != 0)
        {
            return Err(ValidationError::setup(
                "flag does not belong to the MLP workload",
            ));
        }

        let widths = [cursor.count()?, cursor.count()?, cursor.count()?];

        let activation = match cursor.word()? {
            0 => Activation::Relu,
            1 => Activation::Gelu,
            _ => return Err(ValidationError::setup("unknown MLP activation")),
        };

        let (first, second) = (cursor.count()?, cursor.count()?);

        let batches = if schedule_steps.is_some() {
            if first != 0 || second != 0 {
                return Err(ValidationError::setup(
                    "scheduled MLP does not carry repeated microbatches",
                ));
            }
            Vec::new()
        } else if second == 0 {
            vec![first]
        } else {
            vec![first, second]
        };

        let learning_rate = cursor.real()?;
        let first_coefficient = cursor.real()?;
        let second_coefficient = cursor.real()?;
        let epsilon = cursor.real()?;
        let weight_decay = cursor.real()?;

        let update_batches = if let Some(steps) = schedule_steps {
            (0..steps)
                .map(|_| cursor.count())
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };

        let settings = if optimizer == OPTIMIZER_RMSPROP {
            MlpOptimizer::RmsProp(RmsPropSettings {
                learning_rate,
                alpha: first_coefficient,
                momentum: second_coefficient,
                epsilon,
                weight_decay,
                centered: flags & AMSGRAD != 0,
            })
        } else if optimizer == OPTIMIZER_ADAGRAD {
            if flags & AMSGRAD != 0 {
                return Err(ValidationError::setup(
                    "Adagrad has no AMSGrad or centered option",
                ));
            }

            MlpOptimizer::Adagrad(AdagradSettings {
                learning_rate,
                lr_decay: first_coefficient,
                initial_accumulator_value: second_coefficient,
                epsilon,
                weight_decay,
            })
        } else {
            MlpOptimizer::AdamW(AdamWSettings {
                learning_rate,
                beta1: first_coefficient,
                beta2: second_coefficient,
                epsilon,
                weight_decay,
                amsgrad: flags & AMSGRAD != 0,
            })
        };

        if widths.contains(&0)
            || (schedule_steps.is_none() && first == 0)
            || update_batches.contains(&0)
        {
            return Err(ValidationError::setup("an MLP workload has no empty axis"));
        }

        Ok(Self {
            widths,
            activation,
            batches,
            update_batches,
            settings,
            unused_parameter: flags & UNUSED_PARAMETER != 0,
            zero_gate: flags & ZERO_GATE != 0,
            skip_zero_grad: flags & SKIP_ZERO_GRAD != 0,
            adagrad_clock_offset: flags & ADAGRAD_CLOCK_OFFSET != 0,
        })
    }
}
