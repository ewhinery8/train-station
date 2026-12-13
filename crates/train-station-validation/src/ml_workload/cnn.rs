//! Candidate side of the `cnn_sgd` workload: the examples' `Conv2d`, `max_pool2d_with`,
//! `avg_pool2d_with`, `global_mean_pool2d`, `Linear`, `mse` and `Sgd`.
use train_station::{ConvOptions, ConvPadding, Tensor};
use train_station_examples::layers::Activation;
use train_station_examples::layers::conv::{Conv2d, ConvSpec};
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::pooling::{
    AvgPoolOptions, MaxPoolOptions, Window, avg_pool2d_with, global_mean_pool2d, max_pool2d_with,
};
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::Sgd;
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::cnn_spec::{CnnSpec, ConvLayer};

pub(super) struct Run {
    spec: CnnSpec,
    conv1: Conv2d,
    conv2: Conv2d,
    head: Linear,
    store: Parameters,
    optimizer: Sgd,
    data: Vec<Tensor>,
}

fn conv_spec(layer: ConvLayer, input_channels: usize) -> ConvSpec<2> {
    ConvSpec {
        input_channels,
        output_channels: layer.out_channels,
        kernel: [layer.kernel; 2],
        options: ConvOptions::new()
            .with_stride([layer.stride; 2])
            .with_padding(ConvPadding::Zeros([layer.padding; 2]))
            .with_dilation([layer.dilation; 2])
            .with_groups(layer.groups),
        bias: true,
    }
}

impl Run {
    /// `inputs` are the initial parameters followed by one input and one target per update.
    pub(super) fn new(spec: &CnnSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.zero_padded_max {
            return Err(ValidationError::setup(
                "the examples' max pool pads with -inf",
            ));
        }
        if spec.dropped_pooling_option.is_some() {
            return Err(ValidationError::setup(
                "the examples' pools keep every pooling option",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let conv1 = Conv2d::new(
            &mut builder,
            "conv1",
            conv_spec(spec.conv1, spec.input_channels),
        )
        .map_err(lift)?;
        let conv2 = Conv2d::new(
            &mut builder,
            "conv2",
            conv_spec(spec.conv2, spec.conv1.out_channels),
        )
        .map_err(lift)?;
        let head_shape = LinearShape {
            input: spec.conv2.out_channels,
            output: spec.outputs,
            bias: true,
        };
        let head = Linear::new(&mut builder, "head", head_shape).map_err(lift)?;
        let mut store = builder.finish();

        if store.entry_shapes() != spec.parameter_shapes() {
            return Err(ValidationError::setup(
                "the examples layers disagree with the workload shapes",
            ));
        }

        let count = store.parameters().len();
        let initial = inputs[..count]
            .iter()
            .map(checked_copy)
            .collect::<Result<Vec<_>, _>>()
            .map_err(operation_error)?;
        store.assign(initial).map_err(operation_error)?;
        let optimizer = Sgd::new(spec.settings, store.parameters()).map_err(operation_error)?;

        Ok(Self {
            spec: spec.clone(),
            conv1,
            conv2,
            head,
            store,
            optimizer,
            data: inputs[count..].to_vec(),
        })
    }

    #[inline]
    pub(super) fn publications(&self) -> Vec<Tensor> {
        self.store.parameters().to_vec()
    }

    /// One update: forward, backward, the SGD step, then the values in layout order.
    pub(super) fn update(
        &mut self,
        step: usize,
        capture: bool,
    ) -> Result<Vec<f32>, ValidationError> {
        let spec = &self.spec;
        let input = self.data[2 * step]
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;
        let target = &self.data[2 * step + 1];
        let store = &self.store;

        let hidden = Activation::Tanh
            .apply(&self.conv1.forward(store, &input).map_err(operation_error)?)
            .map_err(operation_error)?;
        let window = |layer: super::cnn_spec::PoolLayer| Window {
            size: layer.size,
            step: layer.step,
        };
        let max_options = MaxPoolOptions {
            window: window(spec.max_pool),
            border: spec.max_pool.border,
            dilation: spec.max_dilation,
            ceil_mode: spec.max_ceil_mode,
        };
        let pooled = max_pool2d_with(&hidden, &max_options).map_err(operation_error)?;

        let mut second = Activation::Gelu
            .apply(
                &self
                    .conv2
                    .forward(store, &pooled)
                    .map_err(operation_error)?,
            )
            .map_err(operation_error)?;
        if spec.residual {
            second = second.add(&pooled).map_err(operation_error)?;
        }

        let avg_options = AvgPoolOptions {
            window: window(spec.avg_pool),
            border: spec.avg_pool.border,
            divisor: spec.divisor,
            divisor_override: spec.divisor_override,
            ceil_mode: spec.avg_ceil_mode,
        };
        let averaged = avg_pool2d_with(&second, &avg_options).map_err(operation_error)?;
        let features = global_mean_pool2d(&averaged).map_err(operation_error)?;

        let output = self
            .head
            .forward(store, &features)
            .map_err(operation_error)?;
        let loss = mse_loss(&output, target).map_err(operation_error)?;
        loss.backward().map_err(operation_error)?;

        let input_gradient = input
            .grad()
            .ok_or_else(|| ValidationError::setup("the batch input received no gradient"))?;
        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        let gradients = self.store.gradients();
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[output, pooled, averaged, features, input_gradient])?;

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;

        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.velocity())?;
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
