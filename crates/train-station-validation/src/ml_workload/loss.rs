//! Candidate side of the `class_loss` workload: the examples' `cross_entropy_terms` over a
//! logits leaf, updated by `Sgd`.
use train_station::Tensor;
use train_station_examples::losses::{ClassLossOptions, DEFAULT_IGNORE_INDEX, cross_entropy_terms};
use train_station_examples::optimizers::Sgd;
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::spec::ClassSpec;

pub(super) struct Run {
    spec: ClassSpec,
    store: Parameters,
    optimizer: Sgd,
    weights: Option<Tensor>,
    labels: Vec<Tensor>,
}

impl Run {
    /// `inputs` are the logits, the class weights when declared, then one label tensor per
    /// update.
    pub(super) fn new(spec: &ClassSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        let mut builder = Builder::new(Initializer::Blank);
        builder
            .constant("logits", (&[spec.batch, spec.classes], 0.0))
            .map_err(lift)?;

        let mut store = builder.finish();
        let logits = checked_copy(&inputs[0]).map_err(operation_error)?;
        store.assign(vec![logits]).map_err(operation_error)?;
        let optimizer = Sgd::new(spec.settings, store.parameters()).map_err(operation_error)?;
        let first_label = if spec.weights { 2 } else { 1 };

        Ok(Self {
            spec: spec.clone(),
            store,
            optimizer,
            weights: spec.weights.then(|| inputs[1].clone()),
            labels: inputs[first_label..].to_vec(),
        })
    }

    #[inline]
    pub(super) fn publications(&self) -> Vec<Tensor> {
        self.store.parameters().to_vec()
    }

    /// One update: loss terms, backward, the SGD step, then the values of the update in layout
    /// order. A spec without an `ignore_index` takes the LibTorch default, `-100`. A label the
    /// options do not ignore and the classes do not contain is an `Index` error, raised when the
    /// per-sample losses are read.
    pub(super) fn update(
        &mut self,
        step: usize,
        capture: bool,
    ) -> Result<Vec<f32>, ValidationError> {
        let options = ClassLossOptions {
            weights: self.weights.as_ref(),
            ignore_index: self.spec.ignore_index.or(Some(DEFAULT_IGNORE_INDEX)),
            label_smoothing: self.spec.smoothing,
        };

        let logits = self.store.parameters()[0].clone();
        let terms =
            cross_entropy_terms(&logits, &self.labels[step], &options).map_err(operation_error)?;
        let loss = terms.mean().map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        let gradients = self.store.gradients();
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[terms.losses])?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
