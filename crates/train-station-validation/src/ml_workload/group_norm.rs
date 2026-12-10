//! Candidate GroupNorm composition and momentum SGD.
use train_station::{ReduceOptions, Tensor, VarOptions, no_grad};
use train_station_examples::layers::composed::group_norm_composed;
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{GroupNormFault, GroupNormSpec};

pub(super) struct Run {
    spec: GroupNormSpec,
    store: Parameters,
    optimizer: Sgd,
    data: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &GroupNormSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.fault != GroupNormFault::None {
            return Err(ValidationError::setup("reference-only GroupNorm fault"));
        }

        let mut builder = Builder::new(Initializer::Blank);
        builder.constant("gain", (&[4], 1.0)).map_err(lift)?;
        builder.constant("shift", (&[4], 0.0)).map_err(lift)?;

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
                learning_rate: 0.03125,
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
            data: inputs[2..].to_vec(),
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
        let input = self.data[2 * step]
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;
        let parameters = self.store.parameters();
        let output =
            group_norm_composed(&input, self.spec.groups, (&parameters[0], &parameters[1]))
                .map_err(operation_error)?;

        let loss = output
            .mul(&self.data[2 * step + 1])
            .map_err(operation_error)?
            .sum()
            .map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let gradients = self.store.gradients();
        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[
            output,
            input
                .grad()
                .ok_or_else(|| ValidationError::setup("GroupNorm input gradient missing"))?,
        ])?;
        pack.push_tensors(&self.intermediates(&input, step)?)?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }

    fn intermediates(&self, input: &Tensor, step: usize) -> Result<[Tensor; 5], ValidationError> {
        let _guard = no_grad();

        let grouped = input
            .reshape(&[
                2,
                self.spec.groups,
                4 * self.spec.spatial / self.spec.groups,
            ])
            .map_err(operation_error)?;
        let inverse = grouped
            .var_dims(&VarOptions::new([-1isize], true, 0))
            .map_err(operation_error)?
            .add(&Tensor::scalar(1e-5f32).map_err(operation_error)?)
            .map_err(operation_error)?
            .rsqrt()
            .map_err(operation_error)?;
        let mean = grouped
            .mean_dims(&ReduceOptions::new([-1isize], true))
            .map_err(operation_error)?;

        let expand = |tensor: Tensor| {
            tensor
                .expand(grouped.shape())
                .map_err(operation_error)?
                .contiguous()
                .map_err(operation_error)?
                .reshape(input.shape())
                .map_err(operation_error)
        };

        let parameters = self.store.parameters();
        let scale = expand(inverse)?
            .mul(&parameters[0].reshape(&[1, 4, 1]).map_err(operation_error)?)
            .map_err(operation_error)?;
        let affine_input = input.mul(&scale).map_err(operation_error)?;
        let affine_offset = parameters[1]
            .reshape(&[1, 4, 1])
            .map_err(operation_error)?
            .sub(&scale.mul(&expand(mean)?).map_err(operation_error)?)
            .map_err(operation_error)?;

        let seed = &self.data[2 * step + 1];
        let unprojected = scale.mul(seed).map_err(operation_error)?;
        let seeded_input = affine_input.mul(seed).map_err(operation_error)?;
        let seeded_offset = affine_offset.mul(seed).map_err(operation_error)?;

        Ok([
            unprojected,
            affine_input,
            affine_offset,
            seeded_input,
            seeded_offset,
        ])
    }
}
