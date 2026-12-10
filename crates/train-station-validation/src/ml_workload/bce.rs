//! Candidate BCE workload composed from the public loss and SGD implementations.
use train_station::Tensor;
use train_station_examples::losses::bce_with_logits_elements;
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{BceSpec, LossReduction};

pub(super) struct Run {
    spec: BceSpec,
    store: Parameters,
    optimizer: Sgd,
    batches: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &BceSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.unstable {
            return Err(ValidationError::setup("reference-only unstable BCE fault"));
        }

        let mut builder = Builder::new(Initializer::Blank);
        builder.constant("logits", (&[2, 4], 0.0)).map_err(lift)?;
        builder.constant("unused", (&[2], 0.0)).map_err(lift)?;
        let mut store = builder.finish();
        store
            .assign(
                inputs[..2]
                    .iter()
                    .map(checked_copy)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(operation_error)?,
            )
            .map_err(operation_error)?;
        let optimizer = Sgd::new(
            SgdSettings {
                learning_rate: spec.learning_rate,
                momentum: 0.5,
                nesterov: false,
            },
            store.parameters(),
        )
        .map_err(operation_error)?;

        Ok(Self {
            spec: *spec,
            store,
            optimizer,
            batches: inputs[2..].to_vec(),
        })
    }

    #[inline]
    pub(super) fn publications(&self) -> Vec<Tensor> {
        self.store.parameters().to_vec()
    }

    pub(super) fn update(
        &mut self,
        step: usize,
        capture: bool,
    ) -> Result<Vec<f32>, ValidationError> {
        let input = self.batches[3 * step]
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;
        let target = self.batches[3 * step + 1]
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;

        let parameters = self.store.parameters();
        let logits = parameters[0].add(&input).map_err(operation_error)?;
        let terms = bce_with_logits_elements(&logits, &target).map_err(operation_error)?;
        let reduced = match self.spec.reduction {
            LossReduction::None => terms.clone(),
            LossReduction::Sum => terms.sum().map_err(operation_error)?,
            LossReduction::Mean => terms.mean().map_err(operation_error)?,
        };
        let loss = if self.spec.reduction == LossReduction::None {
            reduced
                .reshape(&[8])
                .map_err(operation_error)?
                .mul(&self.batches[3 * step + 2])
                .map_err(operation_error)?
                .sum()
                .map_err(operation_error)?
        } else {
            reduced.clone()
        };

        loss.backward().map_err(operation_error)?;
        let gradients = self.store.gradients();

        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        pack.push_gradients(parameters, &gradients)?;
        pack.push_tensors(&[
            logits,
            terms,
            reduced,
            input.grad().expect("tracked input"),
            target.grad().expect("tracked target"),
        ])?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
