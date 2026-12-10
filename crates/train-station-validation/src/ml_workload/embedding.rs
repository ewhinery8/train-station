//! Candidate embedding lookup and zeros/scatter one-hot products.
use train_station::{Scatter, Tensor};
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::{EmbeddingFault, EmbeddingSpec};

pub(super) struct Run {
    spec: EmbeddingSpec,
    embedding: Embedding,
    store: Parameters,
    optimizer: Sgd,
    batches: Vec<Tensor>,
}

impl Run {
    pub(super) fn new(spec: &EmbeddingSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.fault != EmbeddingFault::None {
            return Err(ValidationError::setup("reference-only embedding fault"));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let embedding = Embedding::new(&mut builder, "table", (5, 3)).map_err(lift)?;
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
                learning_rate: 0.03125,
                momentum: 0.5,
                nesterov: false,
            },
            store.parameters(),
        )
        .map_err(operation_error)?;

        Ok(Self {
            spec: *spec,
            embedding,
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
        let labels = &self.batches[3 * step];
        let index = labels.reshape(&[6, 1]).map_err(operation_error)?;

        let one_hot = Tensor::zeros(&[6, 5])
            .map_err(operation_error)?
            .scatter(Scatter {
                dim: 1,
                index: &index,
                source: &Tensor::ones(&[6, 1]).map_err(operation_error)?,
            })
            .map_err(operation_error)?;

        let lookup = self
            .embedding
            .forward(&self.store, labels)
            .map_err(operation_error)?;

        let product = one_hot
            .matmul(&self.store.value(self.embedding.table))
            .map_err(operation_error)?
            .reshape(&[2, 3, 3])
            .map_err(operation_error)?;

        let output = if self.spec.one_hot_product {
            &product
        } else {
            &lookup
        };

        let masked = if self.spec.masked {
            output
                .mul(
                    &self.batches[3 * step + 1]
                        .cast(&train_station::F32_DTYPE)
                        .map_err(operation_error)?,
                )
                .map_err(operation_error)?
        } else {
            output.clone()
        };

        let loss = masked
            .mul(&self.batches[3 * step + 2])
            .map_err(operation_error)?
            .sum()
            .map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let gradients = self.store.gradients();
        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[one_hot, lookup, product, masked])?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;

        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
