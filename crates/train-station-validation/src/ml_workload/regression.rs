//! Candidate regression workload, composed only from public examples losses and SGD.
use train_station::Tensor;
use train_station_examples::losses::{
    absolute_error, cosine_distance, huber_error, l1_penalty, l2_penalty, smooth_l1_error,
    squared_error,
};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{LossReduction, RegressionLoss, RegressionSpec};

pub(super) struct Run {
    spec: RegressionSpec,
    store: Parameters,
    optimizer: Sgd,
    batches: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &RegressionSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.raw_zero_beta {
            return Err(ValidationError::setup(
                "reference-only raw beta-zero dispatch fault",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        for (name, shape) in [
            ("prediction", &[2, 3][..]),
            ("selected", &[3][..]),
            ("excluded", &[2][..]),
        ] {
            builder.constant(name, (shape, 0.0)).map_err(lift)?;
        }

        let mut store = builder.finish();
        store
            .assign(
                inputs[..3]
                    .iter()
                    .map(checked_copy)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(operation_error)?,
            )
            .map_err(operation_error)?;

        let settings = SgdSettings {
            learning_rate: spec.learning_rate,
            momentum: 0.5,
            nesterov: false,
        };
        let optimizer = Sgd::new(settings, store.parameters()).map_err(operation_error)?;

        Ok(Self {
            spec: spec.clone(),
            store,
            optimizer,
            batches: inputs[3..].to_vec(),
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
        let target = &self.batches[3 * step + 1];
        let parameters = self.store.parameters();
        let prediction = parameters[0].add(&input).map_err(operation_error)?;

        let terms = match self.spec.loss {
            RegressionLoss::Mse => squared_error(&prediction, target),
            RegressionLoss::Mae => absolute_error(&prediction, target),
            RegressionLoss::Huber => huber_error(&prediction, target, self.spec.threshold),
            RegressionLoss::SmoothL1 => smooth_l1_error(&prediction, target, self.spec.threshold),
            RegressionLoss::Cosine => cosine_distance(&prediction, target, self.spec.threshold),
        }
        .map_err(operation_error)?;

        let reduced = match self.spec.reduction {
            LossReduction::None => terms.clone(),
            LossReduction::Sum => terms.sum().map_err(operation_error)?,
            LossReduction::Mean => terms.mean().map_err(operation_error)?,
        };

        let objective = if self.spec.reduction == LossReduction::None {
            reduced
                .reshape(&[self.spec.terms()])
                .map_err(operation_error)?
                .mul(&self.batches[3 * step + 2])
                .map_err(operation_error)?
                .sum()
                .map_err(operation_error)?
        } else {
            reduced.clone()
        };

        let l1 = l1_penalty([&parameters[1]])
            .map_err(operation_error)?
            .mul(&Tensor::scalar(self.spec.l1).map_err(operation_error)?)
            .map_err(operation_error)?;
        let l2 = l2_penalty([&parameters[1]])
            .map_err(operation_error)?
            .mul(&Tensor::scalar(self.spec.l2).map_err(operation_error)?)
            .map_err(operation_error)?;

        let loss = objective
            .add(&l1)
            .map_err(operation_error)?
            .add(&l2)
            .map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let gradients = self.store.gradients();
        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        pack.push_gradients(parameters, &gradients)?;
        pack.push_tensors(&[
            prediction,
            terms,
            reduced,
            input.grad().expect("tracked input"),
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
