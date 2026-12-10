//! Candidate MLP training with the examples' block, MSE and selected optimizer.
use train_station::Tensor;
use train_station_examples::layers::feedforward::Feedforward;
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::{Adagrad, AdamW, RmsProp};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::spec::{MlpOptimizer, MlpSpec, Scope, UNUSED_LENGTH};

pub(super) struct Run {
    spec: MlpSpec,
    model: Feedforward,
    store: Parameters,
    optimizer: Optimizer,
    data: Vec<Tensor>,
}

enum Optimizer {
    AdamW(AdamW),
    RmsProp(RmsProp),
    Adagrad(Adagrad),
}

impl Optimizer {
    fn step(
        &mut self,
        parameters: &mut [Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), ValidationError> {
        match self {
            Self::AdamW(optimizer) => optimizer.step(parameters, gradients),
            Self::RmsProp(optimizer) => optimizer.step(parameters, gradients),
            Self::Adagrad(optimizer) => optimizer.step(parameters, gradients),
        }
        .map_err(operation_error)
    }

    fn pack(&self, pack: &mut Packer) -> Result<(), ValidationError> {
        let steps = match self {
            Self::AdamW(optimizer) => {
                pack.push_tensors(optimizer.first_moment())?;
                pack.push_tensors(optimizer.second_moment())?;
                pack.push_tensors(optimizer.second_moment_max())?;
                optimizer.steps()
            }
            Self::RmsProp(optimizer) => {
                pack.push_tensors(optimizer.square_average())?;
                pack.push_tensors(optimizer.gradient_average())?;
                pack.push_tensors(optimizer.momentum_buffer())?;
                optimizer.steps()
            }
            Self::Adagrad(optimizer) => {
                pack.push_tensors(optimizer.square_sum())?;
                optimizer.steps()
            }
        };

        pack.push(&steps.iter().map(|count| *count as f32).collect::<Vec<_>>());

        Ok(())
    }
}

impl Run {
    /// `inputs` are the initial store entries followed by the per-update batches.
    pub(super) fn new(spec: &MlpSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.adagrad_clock_offset {
            return Err(ValidationError::setup("reference-only Adagrad clock fault"));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let model =
            Feedforward::new(&mut builder, "net", (&spec.widths, spec.activation)).map_err(lift)?;

        if spec.unused_parameter {
            builder
                .constant("unused", (&[UNUSED_LENGTH], 0.0))
                .map_err(lift)?;
        }

        if spec.zero_gate {
            builder
                .constant("gate", (&[UNUSED_LENGTH], 0.0))
                .map_err(lift)?;
        }

        let mut store = builder.finish();

        if store.entry_shapes() != spec.parameter_shapes() {
            return Err(ValidationError::setup(
                "the examples block disagrees with the workload shapes",
            ));
        }

        let count = store.parameters().len();
        let initial = inputs[..count]
            .iter()
            .map(checked_copy)
            .collect::<Result<Vec<_>, _>>()
            .map_err(operation_error)?;
        store.assign(initial).map_err(operation_error)?;

        let optimizer = match spec.settings {
            MlpOptimizer::AdamW(settings) => {
                Optimizer::AdamW(AdamW::new(settings, store.parameters()).map_err(operation_error)?)
            }
            MlpOptimizer::RmsProp(settings) => Optimizer::RmsProp(
                RmsProp::new(settings, store.parameters()).map_err(operation_error)?,
            ),
            MlpOptimizer::Adagrad(settings) => Optimizer::Adagrad(
                Adagrad::new(settings, store.parameters()).map_err(operation_error)?,
            ),
        };

        Ok(Self {
            spec: spec.clone(),
            model,
            store,
            optimizer,
            data: inputs[count..].to_vec(),
        })
    }

    /// One update to the end of `scope`: forward and backward over every microbatch, the
    /// optimizer step, then the values of the update in layout order. A shorter scope packs the
    /// leading groups of the same record and never steps the optimizer, so every update reads
    /// the initial parameters; `ForwardBackward` always clears the gradients it produced.
    pub(super) fn update(
        &mut self,
        step: usize,
        scope: Scope,
    ) -> Result<Vec<f32>, ValidationError> {
        if scope != Scope::Update && self.spec.skip_zero_grad {
            return Err(ValidationError::setup(
                "gradient accumulation across updates needs the complete update scope",
            ));
        }

        let batches = self.spec.batches_at(step);
        let total: usize = batches.iter().sum();
        let cursor = self.spec.data_offset(step);
        let (mut loss, mut outputs, mut input_gradients) = (0.0f32, Vec::new(), Vec::new());
        for (index, rows) in batches.iter().enumerate() {
            let input = self.data[cursor + 2 * index]
                .detach()
                .requires_grad(true)
                .map_err(operation_error)?;
            let target = &self.data[cursor + 2 * index + 1];

            let output = self
                .model
                .forward(&self.store, &input)
                .map_err(operation_error)?;
            outputs.extend(output.to_vec::<f32>().map_err(operation_error)?);
            crate::experiment::step::complete(crate::experiment::step::Phase::Forward);

            let weight = Tensor::scalar(*rows as f32 / total as f32).map_err(operation_error)?;
            let mut scaled = mse_loss(&output, target)
                .and_then(|value| value.mul(&weight))
                .map_err(operation_error)?;

            if self.spec.zero_gate && index == 0 {
                let gate = self.store.parameters().last().unwrap();
                let scale = Tensor::scalar(f32::from(step < 2)).map_err(operation_error)?;
                scaled = scaled
                    .add(
                        &gate
                            .sum()
                            .and_then(|sum| sum.mul(&scale))
                            .map_err(operation_error)?,
                    )
                    .map_err(operation_error)?;
            }

            loss += scaled.to_vec::<f32>().map_err(operation_error)?[0];
            crate::experiment::step::complete(crate::experiment::step::Phase::Loss);

            if scope == Scope::Forward {
                continue;
            }

            scaled.backward().map_err(operation_error)?;
            crate::experiment::step::complete(crate::experiment::step::Phase::Backward);
            let gradient = input
                .grad()
                .ok_or_else(|| ValidationError::setup("the batch input received no gradient"))?;
            input_gradients.extend(gradient.to_vec::<f32>().map_err(operation_error)?);
        }

        let mut pack = Packer::default();
        pack.push(&[loss]);
        if scope == Scope::Forward {
            pack.push(&outputs);
            return Ok(pack.finish());
        }

        let gradients = self.store.gradients();
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push(&outputs);
        pack.push(&input_gradients);
        if scope == Scope::ForwardBackward {
            self.store.zero_gradients().map_err(operation_error)?;
            return Ok(pack.finish());
        }

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)?;
        crate::experiment::step::complete(crate::experiment::step::Phase::Update);
        pack.push_tensors(self.store.parameters())?;
        self.optimizer.pack(&mut pack)?;

        if !(self.spec.skip_zero_grad && step == 1) {
            self.store.zero_gradients().map_err(operation_error)?;
        }

        Ok(pack.finish())
    }
}

mod prepared;
pub(crate) use prepared::Prepared;
