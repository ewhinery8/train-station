//! Candidate sequence through the examples' shared LstmCell and momentum SGD.
use train_station::Tensor;
use train_station_examples::layers::recurrent::{CellShape, LstmCell, LstmState};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{LstmFault, LstmSpec};

pub(super) struct Run {
    spec: LstmSpec,
    cell: LstmCell,
    store: Parameters,
    optimizer: Sgd,
    data: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &LstmSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.fault != LstmFault::None || spec.native_cell {
            return Err(ValidationError::setup(
                "reference-only LSTM fault or cell control",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let cell = LstmCell::new(
            &mut builder,
            "lstm",
            CellShape {
                input: 2,
                hidden: 2,
            },
        )
        .map_err(lift)?;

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
            data: inputs[3..].to_vec(),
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
        let inputs = self.data[8 * step..8 * step + 6]
            .iter()
            .map(|input| input.detach().requires_grad(true).map_err(operation_error))
            .collect::<Result<Vec<_>, _>>()?;

        let mut state = LstmState {
            hidden: inputs[0].clone(),
            cell: inputs[1].clone(),
        };
        let mut states = Vec::with_capacity(8);

        for time in 0..4 {
            if time == 2 && self.spec.truncated {
                state = state.detach();
            }
            state = self
                .cell
                .forward(&self.store, (&inputs[time + 2], &state))
                .map_err(operation_error)?;
            states.extend([state.hidden.clone(), state.cell.clone()]);
        }

        let hidden_loss = state
            .hidden
            .mul(&self.data[8 * step + 6])
            .map_err(operation_error)?
            .sum()
            .map_err(operation_error)?;
        let cell_loss = state
            .cell
            .mul(&self.data[8 * step + 7])
            .map_err(operation_error)?
            .sum()
            .map_err(operation_error)?;
        let loss = hidden_loss.add(&cell_loss).map_err(operation_error)?;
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
