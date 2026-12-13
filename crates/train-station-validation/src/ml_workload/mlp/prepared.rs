//! Stateful numerical trajectory with observation deferred until after completion.

use train_station::Tensor;

use super::{Optimizer, Run};
use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};
use crate::ml_workload::{MlpSpec, Packer, Precision, Request, Scope, Workload};

struct Record {
    losses: Vec<Tensor>,
    outputs: Vec<Tensor>,
    input_gradients: Vec<Tensor>,
    parameters: Vec<Tensor>,
    gradients: Vec<Option<Tensor>>,
    state: Vec<Tensor>,
    steps: Vec<u64>,
}

pub(crate) struct Prepared {
    spec: MlpSpec,
    inputs: Vec<Tensor>,
    run: Run,
    scope: Scope,
    steps: usize,
    records: Vec<Record>,
}

impl Prepared {
    pub(crate) fn publications(&self) -> Vec<Tensor> {
        self.run.store.parameters().to_vec()
    }

    pub(crate) fn new(inputs: &[Tensor], words: &GraphWords) -> Result<Self, ValidationError> {
        let (spec, scope) = match Request::decode(words)? {
            Request::Run(spec) => (spec, Scope::Update),
            Request::Scoped(spec, scope) => (spec, scope),
            Request::Ping => return Err(ValidationError::setup("MLP invocation requires work")),
        };
        if spec.precision != Precision::F32 {
            return Err(ValidationError::setup("candidate MLP supports F32 only"));
        }
        crate::ml_workload::check_inputs(&spec.input_specs(), inputs)?;
        let Workload::Mlp(mlp) = &spec.workload else {
            return Err(ValidationError::setup("prepared workload is not an MLP"));
        };
        let run = Run::new(mlp, inputs)?;
        Ok(Self {
            spec: mlp.clone(),
            inputs: inputs.to_vec(),
            run,
            scope,
            steps: spec.steps,
            records: Vec::new(),
        })
    }

    pub(crate) fn reset(&mut self) -> Result<(), ValidationError> {
        self.records.clear();
        self.run = Run::new(&self.spec, &self.inputs)?;
        Ok(())
    }

    pub(crate) fn invoke(&mut self, capture: bool) -> Result<(), ValidationError> {
        for step in 0..self.steps {
            if let Some(record) = self.run.prepared_update((step, self.scope), capture)? {
                self.records.push(record);
            }
        }
        Ok(())
    }

    pub(crate) fn observe(&self) -> Result<Tensor, ValidationError> {
        if self.records.len() != self.steps {
            return Err(ValidationError::setup(
                "MLP observation requires captured invocation",
            ));
        }
        let mut pack = Packer::default();
        for record in &self.records {
            let mut loss = 0.0f32;
            for part in &record.losses {
                loss += part.to_vec::<f32>().map_err(operation_error)?[0];
            }
            pack.push(&[loss]);
            if self.scope != Scope::Forward {
                pack.push_gradients(&record.parameters, &record.gradients)?;
            }
            pack.push_tensors(&record.outputs)?;
            pack.push_tensors(&record.input_gradients)?;
            if self.scope == Scope::Update {
                pack.push_tensors(&record.parameters)?;
                pack.push_tensors(&record.state)?;
                pack.push(
                    &record
                        .steps
                        .iter()
                        .map(|count| *count as f32)
                        .collect::<Vec<_>>(),
                );
            }
        }
        let values = pack.finish();
        let count = values.len();
        Tensor::from_iter(values, &[count]).map_err(operation_error)
    }
}

impl Run {
    fn prepared_update(
        &mut self,
        (step, scope): (usize, Scope),
        capture: bool,
    ) -> Result<Option<Record>, ValidationError> {
        if scope != Scope::Update && self.spec.skip_zero_grad {
            return Err(ValidationError::setup(
                "gradient accumulation requires update scope",
            ));
        }
        let batches = self.spec.batches_at(step);
        let total: usize = batches.iter().sum();
        let cursor = self.spec.data_offset(step);
        let mut record = Record {
            losses: Vec::new(),
            outputs: Vec::new(),
            input_gradients: Vec::new(),
            parameters: Vec::new(),
            gradients: Vec::new(),
            state: Vec::new(),
            steps: Vec::new(),
        };
        for (index, rows) in batches.iter().enumerate() {
            let input = self.data[cursor + 2 * index]
                .detach()
                .requires_grad(true)
                .map_err(operation_error)?;
            let output = self
                .model
                .forward(&self.store, &input)
                .map_err(operation_error)?;
            output.eval().map_err(operation_error)?;
            crate::experiment::step::complete(crate::experiment::step::Phase::Forward);
            let weight = Tensor::scalar(*rows as f32 / total as f32).map_err(operation_error)?;
            let mut scaled = train_station_examples::losses::mse_loss(
                &output,
                &self.data[cursor + 2 * index + 1],
            )
            .and_then(|value| value.mul(&weight))
            .map_err(operation_error)?;
            if self.spec.zero_gate && index == 0 {
                let scale = Tensor::scalar(f32::from(step < 2)).map_err(operation_error)?;
                scaled = scaled
                    .add(
                        &self
                            .store
                            .parameters()
                            .last()
                            .unwrap()
                            .sum()
                            .and_then(|sum| sum.mul(&scale))
                            .map_err(operation_error)?,
                    )
                    .map_err(operation_error)?;
            }
            scaled.eval().map_err(operation_error)?;
            crate::experiment::step::complete(crate::experiment::step::Phase::Loss);
            if scope != Scope::Forward {
                scaled.backward().map_err(operation_error)?;
                crate::experiment::step::complete(crate::experiment::step::Phase::Backward);
                if capture {
                    record.input_gradients.push(
                        input
                            .grad()
                            .ok_or_else(|| ValidationError::setup("MLP input gradient absent"))?,
                    );
                }
            }
            if capture {
                record.outputs.push(output.detach());
                record.losses.push(scaled.detach());
            }
        }
        if scope != Scope::Forward {
            let gradients = self.store.gradients();
            if capture {
                record.gradients = gradients.clone();
            }
            if scope == Scope::Update {
                self.optimizer
                    .step(self.store.parameters_mut(), &gradients)?;
                crate::experiment::step::complete(crate::experiment::step::Phase::Update);
                if capture {
                    (record.state, record.steps) = self.optimizer.snapshot();
                }
            }
            if !(scope == Scope::Update && self.spec.skip_zero_grad && step == 1) {
                self.store.zero_gradients().map_err(operation_error)?;
            }
        }
        for parameter in self.store.parameters() {
            parameter.eval().map_err(operation_error)?;
            std::hint::black_box(parameter.layout().address_span());
        }
        if capture {
            record.parameters = self.store.parameters().to_vec();
        }
        Ok(capture.then_some(record))
    }
}

impl Optimizer {
    fn snapshot(&self) -> (Vec<Tensor>, Vec<u64>) {
        let mut tensors = Vec::new();
        let steps = match self {
            Self::AdamW(value) => {
                tensors.extend_from_slice(value.first_moment());
                tensors.extend_from_slice(value.second_moment());
                tensors.extend_from_slice(value.second_moment_max());
                value.steps()
            }
            Self::RmsProp(value) => {
                tensors.extend_from_slice(value.square_average());
                tensors.extend_from_slice(value.gradient_average());
                tensors.extend_from_slice(value.momentum_buffer());
                value.steps()
            }
            Self::Adagrad(value) => {
                tensors.extend_from_slice(value.square_sum());
                value.steps()
            }
        };
        (tensors, steps.to_vec())
    }
}

#[cfg(test)]
mod tests;
