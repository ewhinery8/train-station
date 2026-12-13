//! The `norm_bn` workload: batch normalization in train mode (running statistics updated with
//! the unbiased variance), dropout from imported keep-scale tensors, layer normalization and
//! SGD, followed by one inference forward that must use the running statistics and change none.
//!
//! Flat: `x [N, F] -> affine -> bn -> gelu -> dropout -> affine -> layer norm -> mse`.
//! Spatial: `x [N, C, H, W] -> bn -> gelu -> dropout -> global mean -> affine -> layer norm`.
//! The reference-only attributes (`biased_variance`, `eval_batch_statistics`, `momentum`) exist
//! so a planted fault differs from the base row by one word; the candidate refuses them.
use train_station_examples::optimizers::SgdSettings;

use crate::ValidationError;
use crate::ml_workload::layout::{Builder, ELEMENTWISE_STAGES, Group};
use crate::ml_workload::spec::{
    BIASED_VARIANCE, Cursor, EVAL_BATCH_STATISTICS, ElementType, InputSpec, KIND_NORM, NESTEROV,
    OPTIMIZER_SGD, RMS_NORM, push_f32,
};

/// Shape of the network input apart from the batch axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NormInput {
    /// `[N, features]`, entering an affine layer of `channels` outputs.
    Flat { features: usize },
    /// `[N, channels, height, width]`, entering batch normalization directly.
    Spatial { height: usize, width: usize },
}

/// Inverted dropout whose masks the test generates with the examples' `Dropout`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropoutSpec {
    pub rate: f32,
    pub seed: u64,
}

/// One normalization workload: batch normalization, dropout, layer or RMS normalization and SGD.
#[derive(Clone, Debug, PartialEq)]
pub struct NormSpec {
    pub batch: usize,
    /// Channels of batch normalization.
    pub channels: usize,
    pub input: NormInput,
    /// Width of the head and of the layer normalization.
    pub width: usize,
    pub eval_rows: usize,
    pub momentum: f32,
    pub dropout: Option<DropoutSpec>,
    pub settings: SgdSettings,
    /// Reference only: update the running variance with the biased estimator.
    pub biased_variance: bool,
    /// Reference only: the evaluation forward normalizes with batch statistics.
    pub eval_batch_statistics: bool,
    /// The final normalization is RMS normalization (gain only) instead of layer normalization.
    pub rms_final: bool,
}

impl NormSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        let mut flags = NESTEROV * u32::from(self.settings.nesterov);
        flags |= BIASED_VARIANCE * u32::from(self.biased_variance);
        flags |= EVAL_BATCH_STATISTICS * u32::from(self.eval_batch_statistics);
        flags |= RMS_NORM * u32::from(self.rms_final);

        let (features, height, width) = match self.input {
            NormInput::Flat { features } => (features, 0, 0),
            NormInput::Spatial { height, width } => (0, height, width),
        };

        let dropout = self.dropout.unwrap_or(DropoutSpec { rate: 0.0, seed: 0 });
        let mut tail = vec![
            self.batch as u32,
            self.channels as u32,
            features as u32,
            height as u32,
            width as u32,
            self.width as u32,
            self.eval_rows as u32,
        ];

        push_f32(&mut tail, &[self.momentum, dropout.rate]);
        tail.extend([dropout.seed as u32, (dropout.seed >> 32) as u32]);
        push_f32(
            &mut tail,
            &[self.settings.learning_rate, self.settings.momentum],
        );

        (KIND_NORM, OPTIMIZER_SGD, flags, tail)
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        if flags & !(NESTEROV | BIASED_VARIANCE | EVAL_BATCH_STATISTICS | RMS_NORM) != 0 {
            return Err(ValidationError::setup(
                "flag does not belong to the normalization workload",
            ));
        }

        let (batch, channels, features) = (cursor.count()?, cursor.count()?, cursor.count()?);
        let (height, width) = (cursor.count()?, cursor.count()?);
        let (out_width, eval_rows) = (cursor.count()?, cursor.count()?);
        let (momentum, rate) = (cursor.real()?, cursor.real()?);
        let seed = u64::from(cursor.word()?) | (u64::from(cursor.word()?) << 32);

        let settings = SgdSettings {
            learning_rate: cursor.real()?,
            momentum: cursor.real()?,
            nesterov: flags & NESTEROV != 0,
        };

        let input = match (features, height, width) {
            (features, 0, 0) if features > 0 => NormInput::Flat { features },
            (0, height, width) if height > 0 && width > 0 => NormInput::Spatial { height, width },
            _ => {
                return Err(ValidationError::setup(
                    "a normalization input is flat or spatial, not both",
                ));
            }
        };

        let spec = Self {
            batch,
            channels,
            input,
            width: out_width,
            eval_rows,
            momentum,
            dropout: (rate > 0.0).then_some(DropoutSpec { rate, seed }),
            settings,
            biased_variance: flags & BIASED_VARIANCE != 0,
            eval_batch_statistics: flags & EVAL_BATCH_STATISTICS != 0,
            rms_final: flags & RMS_NORM != 0,
        };

        let sane = batch > 1 && channels > 0 && out_width > 0 && eval_rows > 1;

        if !sane || !(0.0..=1.0).contains(&rate) || !(0.0..=1.0).contains(&momentum) {
            return Err(ValidationError::setup(
                "the normalization workload shape is not valid",
            ));
        }

        Ok(spec)
    }

    /// `[N, ...]` shape of a batch of `rows` inputs.
    pub fn input_shape(&self, rows: usize) -> Vec<usize> {
        match self.input {
            NormInput::Flat { features } => vec![rows, features],
            NormInput::Spatial { height, width } => vec![rows, self.channels, height, width],
        }
    }

    /// Shape of the batch-normalized activation of `rows` inputs.
    pub fn activation_shape(&self, rows: usize) -> Vec<usize> {
        match self.input {
            NormInput::Flat { .. } => vec![rows, self.channels],
            NormInput::Spatial { height, width } => vec![rows, self.channels, height, width],
        }
    }

    /// Count of values per channel that batch statistics reduce over.
    fn reduction(&self, rows: usize) -> usize {
        match self.input {
            NormInput::Flat { .. } => rows,
            NormInput::Spatial { height, width } => rows * height * width,
        }
    }

    /// Name and shape of every parameter, then every state tensor.
    pub fn parameter_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let (channels, width) = (self.channels, self.width);
        let mut shapes = Vec::new();

        if let NormInput::Flat { features } = self.input {
            shapes.push(("aff1.weight".to_owned(), vec![channels, features]));
            shapes.push(("aff1.bias".to_owned(), vec![channels]));
        }

        shapes.extend([
            ("bn.gain".to_owned(), vec![channels]),
            ("bn.shift".to_owned(), vec![channels]),
            ("head.weight".to_owned(), vec![width, channels]),
            ("head.bias".to_owned(), vec![width]),
            ("ln.gain".to_owned(), vec![width]),
        ]);

        if !self.rms_final {
            shapes.push(("ln.shift".to_owned(), vec![width]));
        }

        shapes.extend([
            ("bn.running_mean".to_owned(), vec![channels]),
            ("bn.running_variance".to_owned(), vec![channels]),
        ]);

        shapes
    }

    /// Number of trainable parameters (the rest are running statistics).
    pub fn parameter_count(&self) -> usize {
        self.parameter_shapes().len() - 2
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let f32_input = |shape: Vec<usize>| InputSpec {
            element: ElementType::F32,
            shape,
        };

        let mut inputs: Vec<InputSpec> = self
            .parameter_shapes()
            .into_iter()
            .map(|(_, shape)| f32_input(shape))
            .collect();

        for _ in 0..steps {
            inputs.push(f32_input(self.input_shape(self.batch)));
            inputs.push(f32_input(vec![self.batch, self.width]));
            if self.dropout.is_some() {
                inputs.push(f32_input(self.activation_shape(self.batch)));
            }
        }

        inputs.push(f32_input(self.input_shape(self.eval_rows)));

        inputs
    }

    /// Contraction and reduction lengths before batch normalization, of its statistics, and
    /// after it, for a batch of `rows`.
    fn chain(&self, rows: usize) -> (u64, u64, u64) {
        let (before, after) = match self.input {
            NormInput::Flat { features } => (features, self.channels),
            NormInput::Spatial { height, width } => (0, height * width + self.channels),
        };

        (
            before as u64,
            self.reduction(rows) as u64,
            (after + self.width) as u64,
        )
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        let (before, statistics, after) = self.chain(self.batch);
        let forward = before + statistics + after;
        let stages = ELEMENTWISE_STAGES;
        let gradient = 2 * forward + self.batch as u64 + stages;
        let shapes = self.parameter_shapes();
        let count = self.parameter_count();
        let numel = |shape: &[usize]| shape.iter().product::<usize>();
        let rows = self.batch;

        builder.push(
            ("loss", Group::Loss),
            (1, forward + (rows * self.width) as u64 + stages),
        );
        builder.push(("flags", Group::Flags), (count, 0));

        for (name, shape) in &shapes[..count] {
            builder.push((name, Group::Gradient), (numel(shape), gradient));
        }

        builder.push(
            ("output", Group::Output),
            (rows * self.width, forward + stages),
        );
        builder.push(
            ("bn_output", Group::Activation),
            (
                numel(&self.activation_shape(rows)),
                before + statistics + stages,
            ),
        );
        builder.push(
            ("input", Group::InputGradient),
            (numel(&self.input_shape(rows)), 2 * forward + stages),
        );

        for group in [Group::Parameter, Group::Velocity] {
            for (name, shape) in &shapes[..count] {
                builder.push((name, group), (numel(shape), gradient));
            }
        }

        for (name, group) in [
            ("running_mean", Group::RunningMean),
            ("running_variance", Group::RunningVariance),
        ] {
            builder.push((name, group), (self.channels, statistics + stages));
        }
    }

    /// The trailing inference pass: its output and the running statistics after it.
    pub(super) fn layout_evaluation(&self, builder: &mut Builder) {
        let (before, _, after) = self.chain(self.eval_rows);
        let stages = ELEMENTWISE_STAGES;

        builder.push(
            ("eval_output", Group::EvalOutput),
            (self.eval_rows * self.width, before + after + stages),
        );

        // The running statistics were built by `steps` updates; the depth scales with the step.
        let statistics = self.reduction(self.batch) as u64 + stages;

        for (name, group) in [
            ("eval_running_mean", Group::RunningMean),
            ("eval_running_variance", Group::RunningVariance),
        ] {
            builder.push((name, group), (self.channels, statistics));
        }
    }
}
