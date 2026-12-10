//! You want a model and there is no `Module` class to inherit from. A model here is a plain
//! struct of layers plus a `forward` method; its parameters live in one `Parameters` and
//! the layers hold only `Param` handles. This program writes one small model by hand, then builds
//! an `Mlp`, a `Cnn`, a `Gru` and a one-block `Transformer` from the shared layers and runs one
//! forward and one backward pass of each. Guide: `docs/tutorials/models_and_training/models.md`.
use train_station::{Tensor, TensorError};
use train_station_examples::data::Stream;
use train_station_examples::layers::Activation;
use train_station_examples::layers::Mode;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::losses::cross_entropy;
use train_station_examples::models::{Architecture, Model};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

/// A model is a struct of layers: an input layer, a hidden layer and an output layer.
/// `Linear` is `Copy`: two `Param` handles, no Tensors.
struct ThreeLayers {
    input_layer: Linear,
    hidden_layer: Linear,
    output_layer: Linear,
}

impl ThreeLayers {
    fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let layer = |input, output| LinearShape {
            input,
            output,
            bias: true,
        };

        Ok(Self {
            input_layer: Linear::new(builder, "input_layer", layer(4, 64))?,
            hidden_layer: Linear::new(builder, "hidden_layer", layer(64, 64))?,
            output_layer: Linear::new(builder, "output_layer", layer(64, 3))?,
        })
    }

    /// `[batch, 4] -> [batch, 3]`: the `Parameters` are passed in, never owned by the model.
    fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let first = Activation::Gelu.apply(&self.input_layer.forward(store, input)?)?;
        let second = Activation::Gelu.apply(&self.hidden_layer.forward(store, &first)?)?;
        self.output_layer.forward(store, &second)
    }
}

fn step_1_a_model_is_a_struct(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 1: a model is a struct of layers (input, hidden, output) plus forward"
    );

    let mut builder = Builder::new(Initializer::random(1));
    let model = ThreeLayers::new(&mut builder)?;
    let store = builder.finish();

    for (name, tensor) in store.entries() {
        say!(report, "  parameter {name:<14} {:?}", tensor.shape());
    }

    let input = Stream::new(2).normal(&[5, 4], 1.0)?;
    let output = model.forward(&store, &input)?;
    say!(
        report,
        "forward {:?} -> {:?}",
        input.shape(),
        output.shape()
    );
    ensure(
        output.shape() == [5, 3],
        "the model maps 4 features to 3 outputs",
    )
}

/// One forward and one backward pass of `architecture` on four generated samples.
fn run_model(
    report: &mut Report,
    architecture: Architecture,
    flow: &str,
) -> Result<(), ExampleError> {
    say!(report, "{}: {flow}", architecture.name());

    let mut builder = Builder::new(Initializer::random(10));
    let model = Model::new(architecture, &mut builder)?;
    let mut store = builder.finish();

    let (inputs, labels) = architecture.samples(&mut Stream::new(11), 4)?;
    let logits = model.forward(&mut store, (&inputs, Mode::Train))?;
    let targets = labels.reshape(&[labels.numel()])?;
    say!(
        report,
        "  inputs {:?} -> logits {:?}; labels {:?}",
        inputs.shape(),
        logits.shape(),
        targets.shape()
    );

    let loss = cross_entropy(&logits, &targets)?;
    loss.backward()?;

    let reached = store.gradients().iter().flatten().count();
    say!(
        report,
        "  loss {:.4}; {reached} of {} parameter tensors got a gradient ({} elements), {} buffers",
        loss.item::<f32>()?,
        store.parameters().len(),
        store.parameter_elements(),
        store.buffer_names().len()
    );
    store.zero_gradients()?;
    ensure(
        reached == store.parameters().len(),
        "every parameter feeds the loss",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    step_1_a_model_is_a_struct(&mut report)?;

    say!(report, "step 2: Mlp (linear layers and an activation)");
    run_model(
        &mut report,
        Architecture::Mlp,
        "[B,2] -> 64 -> 64 -> [B,2] tanh MLP",
    )?;

    say!(
        report,
        "step 3: Cnn (convolution, batch norm with running state, pooling)"
    );
    let flow = "[B,8,8,1] -> conv3x3 [B,16,6,6] -> batch norm -> relu -> max pool [B,16,3,3] -> [B,144] -> [B,3]";
    run_model(&mut report, Architecture::Cnn, flow)?;

    say!(
        report,
        "step 4: Gru (one cell, one loop, shared parameters)"
    );
    run_model(
        &mut report,
        Architecture::Gru,
        "[B,16,2] -> GRU cell per step [B,64] -> head [B,2]",
    )?;

    say!(
        report,
        "step 5: Transformer (embeddings, causal attention, residual layers)"
    );
    let flow = "tokens [B,8] -> [B,8,64] -> attention -> feed-forward -> tied head [B,8,8] -> scored rows [B*6,8]";
    run_model(&mut report, Architecture::Transformer, flow)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
