//! Candidate side of the `norm_bn` workload: the examples' `Linear`, `BatchNorm` (train mode
//! with running statistics, then inference), `Dropout`, `LayerNorm` or `RmsNorm`, `mse` and `Sgd`.
use train_station::{GeneratorState, Tensor};
use train_station_examples::layers::dropout::Dropout;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::norm::{BatchNorm, LayerNorm, MOMENTUM, RmsNorm};
use train_station_examples::layers::pooling::global_mean_pool2d;
use train_station_examples::layers::{Activation, Mode};
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::Sgd;
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::norm_spec::{NormInput, NormSpec};

/// The final normalization of the network.
enum LastNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

pub(super) struct Run {
    spec: NormSpec,
    first: Option<Linear>,
    norm: BatchNorm,
    head: Linear,
    last_norm: LastNorm,
    store: Parameters,
    optimizer: Sgd,
    dropout: Option<(Dropout, GeneratorState)>,
    data: Vec<Tensor>,
}

impl Run {
    /// `inputs` are the store entries (parameters, then the two running statistics), then per
    /// update an input, a target and the keep-scale tensor when dropout is declared, and last
    /// the evaluation input.
    ///
    /// # Errors
    /// A setup error for the reference-only attributes: the examples' batch normalization has
    /// one running-variance estimator and one momentum, and an inference pass reads the running
    /// statistics.
    pub(super) fn new(spec: &NormSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.biased_variance || spec.eval_batch_statistics || spec.momentum != MOMENTUM {
            return Err(ValidationError::setup(
                "the examples' batch normalization has one estimator, one momentum and an inference pass on running statistics",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let first = match spec.input {
            NormInput::Flat { features } => {
                let shape = LinearShape {
                    input: features,
                    output: spec.channels,
                    bias: true,
                };
                Some(Linear::new(&mut builder, "aff1", shape).map_err(lift)?)
            }
            NormInput::Spatial { .. } => None,
        };

        let norm = BatchNorm::new(&mut builder, "bn", spec.channels).map_err(lift)?;
        let head_shape = LinearShape {
            input: spec.channels,
            output: spec.width,
            bias: true,
        };
        let head = Linear::new(&mut builder, "head", head_shape).map_err(lift)?;

        let last_norm = if spec.rms_final {
            LastNorm::Rms(RmsNorm::new(&mut builder, "ln", spec.width).map_err(lift)?)
        } else {
            LastNorm::Layer(LayerNorm::new(&mut builder, "ln", spec.width).map_err(lift)?)
        };

        let mut store = builder.finish();

        if store.entry_shapes() != spec.parameter_shapes() {
            return Err(ValidationError::setup(
                "the examples layers disagree with the workload shapes",
            ));
        }

        let entries = spec.parameter_shapes().len();
        let initial = inputs[..entries]
            .iter()
            .map(checked_copy)
            .collect::<Result<Vec<_>, _>>()
            .map_err(operation_error)?;
        store.assign(initial).map_err(operation_error)?;
        let optimizer = Sgd::new(spec.settings, store.parameters()).map_err(operation_error)?;

        let dropout = spec.dropout.map(|dropout| {
            let key = GeneratorState::new(dropout.seed).with_counter(0);
            (Dropout { rate: dropout.rate }, key)
        });

        Ok(Self {
            spec: spec.clone(),
            first,
            norm,
            head,
            last_norm,
            store,
            optimizer,
            dropout,
            data: inputs[entries..].to_vec(),
        })
    }

    /// Everything after batch normalization: gelu, dropout (applied in train mode only),
    /// pooling for spatial input, the head and layer normalization.
    fn tail(&mut self, normalized: &Tensor, mode: Mode) -> Result<Tensor, ValidationError> {
        let mut hidden = Activation::Gelu
            .apply(normalized)
            .map_err(operation_error)?;

        if let Some((dropout, key)) = &mut self.dropout {
            let (kept, next) = dropout
                .forward(&hidden, (mode, *key))
                .map_err(operation_error)?;
            hidden = kept;
            *key = next;
        }

        if matches!(self.spec.input, NormInput::Spatial { .. }) {
            hidden = global_mean_pool2d(&hidden).map_err(operation_error)?;
        }

        let projected = self
            .head
            .forward(&self.store, &hidden)
            .map_err(operation_error)?;

        match &self.last_norm {
            LastNorm::Layer(norm) => norm.forward(&self.store, &projected),
            LastNorm::Rms(norm) => norm.forward(&self.store, &projected),
        }
        .map_err(operation_error)
    }

    fn front(&self, input: &Tensor) -> Result<Tensor, ValidationError> {
        match &self.first {
            Some(affine) => affine.forward(&self.store, input).map_err(operation_error),
            None => Ok(input.clone()),
        }
    }

    fn running(&self) -> [Tensor; 2] {
        [
            self.store.buffer(self.norm.running_mean).clone(),
            self.store.buffer(self.norm.running_variance).clone(),
        ]
    }

    #[inline]
    pub(super) fn publications(&self) -> Vec<Tensor> {
        self.store.parameters().to_vec()
    }

    /// One update, then (after the last) the inference pass; the values in layout order.
    pub(super) fn update(
        &mut self,
        (step, last): (usize, bool),
        capture: bool,
    ) -> Result<Vec<f32>, ValidationError> {
        let stride = if self.spec.dropout.is_some() { 3 } else { 2 };
        let input = self.data[stride * step]
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;
        let target = self.data[stride * step + 1].clone();

        let before = self.front(&input)?;
        let normalized = self
            .norm
            .forward(&mut self.store, (&before, Mode::Train))
            .map_err(operation_error)?;
        let output = self.tail(&normalized, Mode::Train)?;
        let loss = mse_loss(&output, &target).map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let input_gradient = input
            .grad()
            .ok_or_else(|| ValidationError::setup("the batch input received no gradient"))?;

        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        let gradients = self.store.gradients();
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[output, normalized, input_gradient])?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        pack.push_tensors(&self.running())?;
        self.store.zero_gradients().map_err(operation_error)?;

        if last {
            let evaluation = self.data[stride * self.spec_steps()].clone();
            let before = self.front(&evaluation)?;
            let normalized = self
                .norm
                .forward(&mut self.store, (&before, Mode::Inference))
                .map_err(operation_error)?;
            let output = self.tail(&normalized, Mode::Inference)?;
            pack.push_tensors(&[output])?;
            pack.push_tensors(&self.running())?;
        }

        Ok(pack.finish())
    }

    /// Updates in the declared run (the evaluation input follows the last one).
    fn spec_steps(&self) -> usize {
        let stride = if self.spec.dropout.is_some() { 3 } else { 2 };
        (self.data.len() - 1) / stride
    }
}
