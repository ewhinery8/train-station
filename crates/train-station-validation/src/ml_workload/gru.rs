//! Candidate sequence through the examples' shared GruCell and momentum SGD.
use train_station::Tensor;
use train_station_examples::layers::recurrent::{CellShape, GruCell};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{GruFault, GruSpec};

pub(super) struct Run {
    spec: GruSpec,
    cell: GruCell,
    store: Parameters,
    optimizer: Sgd,
    data: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &GruSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.fault != GruFault::None || spec.native_cell {
            return Err(ValidationError::setup(
                "reference-only GRU fault or cell control",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let cell = GruCell::new(
            &mut builder,
            "gru",
            CellShape {
                input: 2,
                hidden: 2,
            },
        )
        .map_err(lift)?;

        let mut store = builder.finish();
        store
            .assign(
                inputs[..4]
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
            cell,
            store,
            optimizer,
            data: inputs[4..].to_vec(),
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
        let inputs = self.data[6 * step..6 * step + 5]
            .iter()
            .map(|input| input.detach().requires_grad(true).map_err(operation_error))
            .collect::<Result<Vec<_>, _>>()?;

        let mut hidden = inputs[0].clone();
        let mut states = Vec::with_capacity(4);

        for time in 0..4 {
            if time == 2 && self.spec.truncated {
                hidden = hidden.detach();
            }
            hidden = self
                .cell
                .forward(&self.store, (&inputs[time + 1], &hidden))
                .map_err(operation_error)?;
            states.push(hidden.clone());
        }

        let loss = hidden
            .mul(&self.data[6 * step + 5])
            .map_err(operation_error)?
            .sum()
            .map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let gradients = self.store.gradients();
        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&states)?;
        pack.push_gradients(
            &inputs,
            &inputs.iter().map(Tensor::grad).collect::<Vec<_>>(),
        )?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
