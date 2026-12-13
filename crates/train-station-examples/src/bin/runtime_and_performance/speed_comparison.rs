//! You want to know how fast Train Station is on the shapes real models use, next to PyTorch on
//! the same machine. Step 1 times eleven core operations at BERT-base, GPT-2-small, ResNet,
//! ImageNet and SAC/TD3 sizes, each as one call of forward, reduction to a scalar and backward.
//! Step 2 times full training steps (forward, cross entropy, backward, one AdamW update) of an MLP
//! and of a two-block pre-norm transformer encoder at batches 32 and 64. Every input is F32 on the
//! CPU, on the default runtime and its default workers. Each item prints one
//! `host: <name> <shape> median <ms> min <ms> calls <n>` line, the same names in the same order as
//! the PyTorch twin. `--only ops|training` and `--batch 32|64` narrow the run. Timing depends on
//! the machine and the build profile, and nothing asserts on it.
//! See `docs/performance.md#speed-comparison`.
use std::time::{Duration, Instant};

use train_station::{
    AttentionOptions, ConvOptions, ConvPadding, GeluApproximation, IntegerRange, ReduceOptions,
    Tensor, TensorError, default_runtime,
};
use train_station_examples::data::Stream;
use train_station_examples::layers::Activation;
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention};
use train_station_examples::layers::feedforward::{Feedforward, ResidualFeedforward};
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::layers::norm::LayerNorm;
use train_station_examples::optimizers::{AdamW, AdamWSettings, zero_gradients};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

/// Warm-up calls, enough for the plan cache and automatic tuning; warm-up ends early once it has
/// run [`WARMUP_TIME`] over three calls or more. Timed calls go on until they total [`TIMED`] and
/// at least [`MINIMUM_CALLS`] ran. A debug build is checked, not timed: one call of each.
const WARMUP: usize = if cfg!(debug_assertions) { 1 } else { 10 };
const WARMUP_TIME: Duration = Duration::from_millis(500);
const TIMED: Duration = Duration::from_secs(if cfg!(debug_assertions) { 0 } else { 1 });
const MINIMUM_CALLS: usize = if cfg!(debug_assertions) { 1 } else { 5 };
const BATCHES: [usize; 2] = [32, 64];
const CLASSES: usize = 3;
/// MLP input width and transformer token features.
const FEATURES: usize = 64;
const TOKENS: usize = 64;
const WIDTH: usize = 256;
/// Attention heads: 4 heads of 64 features.
const HEADS: usize = 4;
const FEEDFORWARD: usize = 1024;
const BLOCKS: usize = 2;
const ADAMW: AdamWSettings = AdamWSettings {
    learning_rate: 1e-3,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1e-8,
    weight_decay: 0.01,
    amsgrad: false,
};

/// One core operation, timed as forward, reduction to a scalar and backward.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Operation {
    LinearRl,
    LinearProjection,
    LinearFeedforward,
    Matmul,
    Attention,
    CausalAttention,
    LayerNorm,
    Softmax,
    Gelu,
    CrossEntropy,
    Conv2d,
}

impl Operation {
    const ALL: [Self; 11] = [
        Self::LinearRl,
        Self::LinearProjection,
        Self::LinearFeedforward,
        Self::Matmul,
        Self::Attention,
        Self::CausalAttention,
        Self::LayerNorm,
        Self::Softmax,
        Self::Gelu,
        Self::CrossEntropy,
        Self::Conv2d,
    ];

    /// Name and shape label.
    const fn describe(self) -> (&'static str, &'static str) {
        match self {
            Self::LinearRl => ("linear-rl", "x[256,256]w[256,256]+b"),
            Self::LinearProjection => ("linear-proj", "x[32,128,768]w[768,768]+b"),
            Self::LinearFeedforward => ("linear-ffn", "x[32,128,768]w[3072,768]+b"),
            Self::Matmul => ("matmul-1024", "[1024,1024]@[1024,1024]"),
            Self::Attention => ("attention", "qkv[32,12,128,64]"),
            Self::CausalAttention => ("attention-causal", "qkv[8,12,512,64]causal"),
            Self::LayerNorm => ("layer-norm", "x[32,128,768]w[768]+b"),
            Self::Softmax => ("softmax", "x[32,12,128,128]dim-1"),
            Self::Gelu => ("gelu", "x[32,128,3072]erf"),
            Self::CrossEntropy => ("cross-entropy", "logits[256,1000]i64"),
            Self::Conv2d => ("conv2d", "x[32,64,56,56]w[64,64,3,3]p1+b"),
        }
    }

    /// The leaves that receive gradients and, for cross entropy, the I64 class targets.
    ///
    /// Sources: SAC/TD3 defaults (hidden 256, batch 256); BERT-base (width 768, 12 heads of 64,
    /// feed-forward 3072) at batch 32 and sequence 128; a GPT-2-small-style context of 512 at
    /// batch 8; ImageNet's 1000 classes; ResNet stage 1 (64 channels at 56 x 56).
    fn inputs(self, stream: &mut Stream) -> Result<Inputs, ExampleError> {
        // The work does not depend on the values, so every leaf is standard normal.
        let shapes: &[&[usize]] = match self {
            Self::LinearRl => &[&[256, 256], &[256, 256], &[256]],
            Self::LinearProjection => &[&[32, 128, 768], &[768, 768], &[768]],
            Self::LinearFeedforward => &[&[32, 128, 768], &[3072, 768], &[3072]],
            Self::Matmul => &[&[1024, 1024], &[1024, 1024]],
            Self::Attention => &[&[32, 12, 128, 64], &[32, 12, 128, 64], &[32, 12, 128, 64]],
            Self::CausalAttention => &[&[8, 12, 512, 64], &[8, 12, 512, 64], &[8, 12, 512, 64]],
            Self::LayerNorm => &[&[32, 128, 768], &[768], &[768]],
            Self::Softmax => &[&[32, 12, 128, 128]],
            Self::Gelu => &[&[32, 128, 3072]],
            Self::CrossEntropy => &[&[256, 1000]],
            Self::Conv2d => &[&[32, 64, 56, 56], &[64, 64, 3, 3], &[64]],
        };
        let leaves = shapes
            .iter()
            .map(|shape| leaf(stream, shape))
            .collect::<Result<Vec<_>, _>>()?;

        let targets = (self == Self::CrossEntropy)
            .then(|| stream.integers(&[256], IntegerRange::new(0, 1000)))
            .transpose()?;
        if let Some(targets) = &targets {
            targets.eval()?;
        }

        Ok(Inputs { leaves, targets })
    }

    /// The scalar whose backward the item times: the operation, then `sum` (cross entropy is
    /// already a mean).
    fn forward(self, inputs: &Inputs) -> Result<Tensor, TensorError> {
        let leaves = &inputs.leaves;
        let output = match self {
            Self::LinearRl | Self::LinearProjection | Self::LinearFeedforward => {
                leaves[0].linear(&leaves[1], Some(&leaves[2]))?
            }
            Self::Matmul => leaves[0].matmul(&leaves[1])?,
            Self::Attention => leaves[0].scaled_dot_product_attention(&leaves[1], &leaves[2])?,
            Self::CausalAttention => {
                let causal = AttentionOptions::new().with_causal(true);
                leaves[0].scaled_dot_product_attention_with(&leaves[1], &leaves[2], None, causal)?
            }
            Self::LayerNorm => leaves[0].layer_norm(&[768], Some(&leaves[1]), Some(&leaves[2]))?,
            Self::Softmax => leaves[0].softmax(-1)?,
            Self::Gelu => leaves[0].gelu(GeluApproximation::Erf)?,
            Self::CrossEntropy => {
                let targets = inputs.targets.as_ref().expect("cross entropy has targets");
                return leaves[0].cross_entropy(targets);
            }
            Self::Conv2d => {
                let padded = ConvOptions::new().with_padding(ConvPadding::Zeros([1, 1]));
                leaves[0].conv2d(&leaves[1], Some(&leaves[2]), padded)?
            }
        };
        output.sum()
    }
}

struct Inputs {
    leaves: Vec<Tensor>,
    targets: Option<Tensor>,
}

/// A realized normal leaf that requires gradients.
fn leaf(stream: &mut Stream, shape: &[usize]) -> Result<Tensor, ExampleError> {
    let tensor = stream.normal(shape, 1.0)?;
    tensor.eval()?;
    Ok(tensor.requires_grad(true)?)
}

/// One timed call: forward, backward, every gradient realized, then the gradients cleared
/// (`zero_grad` sets them to `None`, as `tensor.grad = None` does in PyTorch).
fn forward_backward(operation: Operation, inputs: &Inputs) -> Result<Tensor, ExampleError> {
    let loss = operation.forward(inputs)?;
    loss.backward()?;

    for gradient in inputs.leaves.iter().filter_map(Tensor::grad) {
        gradient.eval()?;
    }
    zero_gradients(&inputs.leaves)?;
    loss.eval()?;

    Ok(loss.detach())
}

/// An untimed call that checks every gradient: present, finite and of its leaf's shape.
fn check(operation: Operation, inputs: &Inputs) -> Result<(), ExampleError> {
    let (name, _) = operation.describe();
    let loss = operation.forward(inputs)?;
    loss.backward()?;

    for leaf in &inputs.leaves {
        let gradient = leaf.grad().ok_or_else(|| {
            ExampleError::Check(format!("{name}: every leaf receives a gradient"))
        })?;
        // Observation boundary: one scalar per gradient.
        let is_finite = gradient.sum()?.item::<f32>()?.is_finite();
        ensure(
            gradient.shape() == leaf.shape() && is_finite,
            &format!("{name}: every gradient is finite and has its leaf's shape"),
        )?;
    }

    Ok(zero_gradients(&inputs.leaves)?)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Architecture {
    Mlp,
    Transformer,
}

impl Architecture {
    const ALL: [Self; 2] = [Self::Mlp, Self::Transformer];

    /// Name and input shape at `batch`.
    fn describe(self, batch: usize) -> (&'static str, Vec<usize>) {
        match self {
            Self::Mlp => ("mlp", vec![batch, FEATURES]),
            Self::Transformer => ("transformer", vec![batch, TOKENS, FEATURES]),
        }
    }
}

/// One pre-norm encoder block: `h = x + attention(norm(x))`, then `h + feedforward(norm(h))`.
struct Block {
    attention_norm: LayerNorm,
    attention: MultiheadAttention,
    feedforward: ResidualFeedforward,
}

impl Block {
    fn new(builder: &mut Builder, name: &str) -> Result<Self, ExampleError> {
        let named = |part: &str| format!("{name}.{part}");
        let feedforward = (WIDTH, FEEDFORWARD, Activation::Gelu);
        Ok(Self {
            attention_norm: LayerNorm::new(builder, &named("attention_norm"), WIDTH)?,
            attention: MultiheadAttention::new(builder, &named("attention"), (WIDTH, HEADS))?,
            feedforward: ResidualFeedforward::new(builder, &named("feedforward"), feedforward)?,
        })
    }

    fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let normalized = self.attention_norm.forward(store, input)?;
        let attended = self
            .attention
            .forward(store, (&normalized, AttentionMask::Full))?;
        self.feedforward.forward(store, &input.add(&attended)?)
    }
}

/// `[batch, tokens, features]` to class logits: a linear embedding, the encoder blocks, a final
/// layer norm, the mean over tokens and a linear head.
struct Encoder {
    embedding: Linear,
    blocks: Vec<Block>,
    final_norm: LayerNorm,
    head: Linear,
}

impl Encoder {
    fn new(builder: &mut Builder) -> Result<Self, ExampleError> {
        let shape = |input, output| LinearShape {
            input,
            output,
            bias: true,
        };
        Ok(Self {
            embedding: Linear::new(builder, "embedding", shape(FEATURES, WIDTH))?,
            blocks: (0..BLOCKS)
                .map(|index| Block::new(builder, &format!("block{index}")))
                .collect::<Result<_, _>>()?,
            final_norm: LayerNorm::new(builder, "final_norm", WIDTH)?,
            head: Linear::new(builder, "head", shape(WIDTH, CLASSES))?,
        })
    }

    fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let mut hidden = self.embedding.forward(store, input)?;
        for block in &self.blocks {
            hidden = block.forward(store, &hidden)?;
        }

        let pooled = self
            .final_norm
            .forward(store, &hidden)?
            .mean_dims(&ReduceOptions::new([1isize], false))?;
        self.head.forward(store, &pooled)
    }
}

enum Network {
    Mlp(Feedforward),
    Encoder(Encoder),
}

/// One model with its parameters, optimizer and fixed batch.
struct Training {
    network: Network,
    store: Parameters,
    optimizer: AdamW,
    inputs: Tensor,
    labels: Tensor,
}

impl Training {
    fn new(architecture: Architecture, batch: usize) -> Result<Self, ExampleError> {
        let mut builder = Builder::new(Initializer::random(1));
        let network = match architecture {
            Architecture::Mlp => {
                let body = (&[FEATURES, WIDTH, WIDTH, CLASSES][..], Activation::Relu);
                Network::Mlp(Feedforward::new(&mut builder, "mlp", body)?)
            }
            Architecture::Transformer => Network::Encoder(Encoder::new(&mut builder)?),
        };
        let store = builder.finish();
        let optimizer = AdamW::new(ADAMW, store.parameters())?;

        let mut stream = Stream::new(2);
        let (_, shape) = architecture.describe(batch);
        let inputs = stream.normal(&shape, 1.0)?;
        let labels = stream.integers(&[batch], IntegerRange::new(0, CLASSES as i64))?;
        inputs.eval()?;
        labels.eval()?;

        Ok(Self {
            network,
            store,
            optimizer,
            inputs,
            labels,
        })
    }

    /// One step; returns the loss before the update. The updated parameters are realized, so a
    /// timed step includes the whole update.
    fn step(&mut self) -> Result<Tensor, ExampleError> {
        let logits = match &self.network {
            Network::Mlp(body) => body.forward(&self.store, &self.inputs)?,
            Network::Encoder(encoder) => encoder.forward(&self.store, &self.inputs)?,
        };
        let loss = logits.cross_entropy(&self.labels)?;
        loss.backward()?;

        let gradients = self.store.gradients();
        ensure(
            gradients.iter().all(Option::is_some),
            "every parameter receives a gradient",
        )?;
        self.optimizer
            .step(self.store.parameters_mut(), &gradients)?;
        self.store.zero_gradients()?;
        for parameter in self.store.parameters() {
            parameter.eval()?;
        }
        loss.eval()?;

        Ok(loss.detach())
    }
}

/// Median and minimum milliseconds of the timed runs after the warm-up, and their count. Each
/// run is realized inside the timer and read after it stops, so no run can be skipped.
fn measure(
    mut run: impl FnMut() -> Result<Tensor, ExampleError>,
) -> Result<(f64, f64, usize), ExampleError> {
    let started = Instant::now();
    for call in 1..=WARMUP {
        run()?;
        if call >= 3 && started.elapsed() >= WARMUP_TIME {
            break;
        }
    }

    let (mut times, mut total) = (Vec::new(), Duration::ZERO);
    while times.len() < MINIMUM_CALLS || total < TIMED {
        let started = Instant::now();
        let loss = run()?;
        let elapsed = started.elapsed();
        total += elapsed;
        times.push(elapsed.as_secs_f64() * 1e3);
        // Observation boundary: one scalar per run proves the result was produced.
        ensure(
            loss.item::<f32>()?.is_finite(),
            "every timed loss is finite",
        )?;
    }

    times.sort_by(f64::total_cmp);
    Ok((times[times.len() / 2], times[0], times.len()))
}

/// `host: <name> <shape> median <ms> min <ms> calls <n>`, the line the twin prints too.
fn timing_line(name: &str, shape: &str, (median, minimum, calls): (f64, f64, usize)) -> String {
    format!("host: {name:<16} {shape:<30} median {median:>10.3} min {minimum:>10.3} calls {calls}")
}

/// Which items run: `--only ops|training` and `--batch 32|64` (the training batch). These
/// options belong to this program; the rest is the shared command line.
struct Selection {
    operations: bool,
    training: bool,
    batches: Vec<usize>,
}

fn parse_command_line() -> Result<(Selection, Arguments), ExampleError> {
    let mut selection = Selection {
        operations: true,
        training: true,
        batches: BATCHES.to_vec(),
    };
    let mut rest = Vec::new();
    let mut options = std::env::args().skip(1);

    while let Some(option) = options.next() {
        if option != "--only" && option != "--batch" {
            rest.push(option);
            continue;
        }

        let value = options
            .next()
            .ok_or_else(|| ExampleError::Argument(format!("{option} needs a value")))?;
        match (option.as_str(), value.as_str()) {
            ("--only", "ops") => selection.training = false,
            ("--only", "training") => selection.operations = false,
            ("--batch", "32") => selection.batches = vec![32],
            ("--batch", "64") => selection.batches = vec![64],
            _ => {
                return Err(ExampleError::Argument(format!(
                    "`{option} {value}` is not one of --only ops|training, --batch 32|64"
                )));
            }
        }
    }

    Ok((selection, Arguments::parse(env!("CARGO_BIN_NAME"), rest)?))
}

/// The profile is the directory the executable runs from, such as `debug` or `release`.
fn profile() -> String {
    let path = std::env::current_exe().unwrap_or_default();
    let directory = path.parent().and_then(|parent| parent.file_name());
    directory.map_or("unknown".into(), |name| name.to_string_lossy().into_owned())
}

fn main() -> Result<(), ExampleError> {
    let (selection, arguments) = parse_command_line()?;
    let mut report = Report::new();
    let workers = default_runtime()?.cpu_executor().worker_capacity();
    say!(
        report,
        "host: train-station {}, device cpu, {workers} workers (default runtime), build profile {}; timings depend on this machine",
        env!("CARGO_PKG_VERSION"),
        profile()
    );

    if selection.operations {
        say!(
            report,
            "step 1: core operations, F32, one forward + sum + backward per call (ms per call)"
        );
        for operation in Operation::ALL {
            let (name, shape) = operation.describe();
            let inputs = operation.inputs(&mut Stream::new(7))?;
            check(operation, &inputs)?;
            let timing = measure(|| forward_backward(operation, &inputs))?;
            say!(report, "{}", timing_line(name, shape, timing));
        }
    }

    if selection.training {
        say!(
            report,
            "step 2: training steps, forward + cross entropy + backward + AdamW (ms per step)"
        );
        for architecture in Architecture::ALL {
            for &batch in &selection.batches {
                let (name, _) = architecture.describe(batch);
                let mut training = Training::new(architecture, batch)?;
                let timing = measure(|| training.step())?;
                say!(
                    report,
                    "{}",
                    timing_line(name, &format!("batch={batch}"), timing)
                );
            }
        }
    }

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
