//! Typed description of one comparison workload and its wire words.
//!
//! The wire carries only scalars; every value (weights, batches, labels) travels as an input
//! tensor. Each workload kind is composed separately on the candidate side (examples layers)
//! and on the reference side (native ATen), so the words describe a configuration, never a
//! program.
use train_station_examples::optimizers::SgdSettings;

pub use crate::ml_workload::mlp_spec::{MlpOptimizer, MlpSpec};

use crate::ValidationError;
use crate::contract::GraphWords;
use crate::ml_workload::bce_spec::{BceSpec, KIND_BCE};
use crate::ml_workload::cnn_spec::CnnSpec;
use crate::ml_workload::embedding_spec::{EmbeddingSpec, KIND_EMBEDDING};
use crate::ml_workload::group_norm_spec::{GroupNormSpec, KIND_GROUP_NORM};
use crate::ml_workload::gru_spec::{GruSpec, KIND_GRU};
use crate::ml_workload::kl_spec::{KIND_KL, KlSpec};
use crate::ml_workload::layout::Group;
use crate::ml_workload::lstm_spec::{KIND_LSTM, LstmSpec};
use crate::ml_workload::norm_spec::NormSpec;
use crate::ml_workload::regression_spec::{KIND_REGRESSION, RegressionSpec};
use crate::ml_workload::rnn_spec::{KIND_RNN, RnnSpec};
use crate::ml_workload::transformer_spec::TransformerSpec;

/// Opcode of the workload recipe inside the `graph_probe` operation.
pub const OPCODE: u32 = 19;
/// Wire revision. The ping answers it so a stale native shim fails loudly. Revision 2 adds the
/// CNN, normalization and transformer kinds of package B2a. Revision 3 appends the CNN pooling
/// option words (max dilation, both `ceil_mode`s, `divisor_override`) and four reference-only
/// flags that drop one of them. Revision 4 adds RMSProp, revision 5 Adagrad, and revision 6
/// regression/cosine losses, seeded reductions and selected-parameter penalties. Revision 7
/// adds BCE with logits and the reference-only unstable form. Revision 8 adds KL with
/// explicit zero-target sanitation and native-only counterexamples. Revision 9 adds
/// exact-label embedding/one-hot training and application padding masks. Revision 10 adds
/// GroupNorm composition with input VJPs and affine-parameter updates. Revision 11 adds
/// four-timestep vanilla RNN sequences with full/truncated history. Revision 12 adds
/// GRU sequences, reset-side faults and the independent native GRUCell control. Revision 13
/// adds LSTM hidden/cell sequences, partial detach faults and a native LSTMCell control.
/// Revision 14 extends transformer words with tied output and shared-table gradient faults.
/// Revision 15 adds the forward and forward+backward scope flags (see [`Scope`]).
pub const ABI: u32 = 15;
/// Length of the unused extra parameter of an MLP workload.
pub const UNUSED_LENGTH: usize = 3;
/// Minimum number of updates of a comparison (acceptance protocol item 3).
pub const MINIMUM_STEPS: usize = 3;

const KIND_PING: u32 = 0;
pub(super) const KIND_MLP: u32 = 1;
/// Explicit per-update MLP batches; the original kind retains byte-identical microbatch words.
pub(super) const KIND_MLP_BATCH_SCHEDULE: u32 = 14;
const KIND_CLASS_LOSS: u32 = 2;
pub(super) const KIND_CNN: u32 = 3;
pub(super) const KIND_NORM: u32 = 4;
pub(super) const KIND_TRANSFORMER: u32 = 5;
pub(super) const OPTIMIZER_SGD: u32 = 0;
pub(super) const OPTIMIZER_ADAM: u32 = 1;
pub(super) const OPTIMIZER_ADAMW: u32 = 2;
pub(super) const OPTIMIZER_RMSPROP: u32 = 3;
pub(super) const OPTIMIZER_ADAGRAD: u32 = 4;
pub(super) const AMSGRAD: u32 = 1;
pub(super) const NESTEROV: u32 = 2;
pub(super) const SKIP_ZERO_GRAD: u32 = 4;
pub(super) const UNUSED_PARAMETER: u32 = 8;
const CLASS_WEIGHTS: u32 = 16;
const IGNORE_INDEX: u32 = 32;
/// Reference-only attribute: the running variance is updated with the biased estimator.
pub(super) const BIASED_VARIANCE: u32 = 64;
/// Reference-only attribute: the evaluation forward uses batch statistics.
pub(super) const EVAL_BATCH_STATISTICS: u32 = 128;
/// Reference-only attribute: the attention mask has the opposite polarity.
pub(super) const FLIP_MASK: u32 = 256;
/// An extra parameter whose gradient is present but exactly zero from the third update on.
pub(super) const ZERO_GATE: u32 = 512;
/// Reference-only attribute: the mask zeroes probabilities after the softmax (no renormalizing).
pub(super) const MASK_AFTER_SOFTMAX: u32 = 1024;
/// Reference-only attribute: attention scores are not scaled by `1 / sqrt(head_width)`.
pub(super) const OMIT_SCALE: u32 = 2048;
/// The final normalization is RMS normalization (gain only) instead of layer normalization.
pub(super) const RMS_NORM: u32 = 4096;
/// The second convolution block carries a residual (identity) connection from its input.
pub(super) const RESIDUAL: u32 = 8192;
/// Reference-only attribute: the max pool border is zero instead of `-inf`.
pub(super) const ZERO_PAD_MAX: u32 = 16384;
/// Reference-only attribute: the max pool ignores `ceil_mode`.
pub(super) const DROP_MAX_CEIL: u32 = 32768;
/// Reference-only attribute: the max pool ignores its dilation.
pub(super) const DROP_MAX_DILATION: u32 = 65536;
/// Reference-only attribute: the average pool ignores `ceil_mode`.
pub(super) const DROP_AVG_CEIL: u32 = 131072;
/// Reference-only attribute: the average pool ignores `divisor_override`.
pub(super) const DROP_DIVISOR_OVERRIDE: u32 = 262144;
pub(super) const ADAGRAD_CLOCK_OFFSET: u32 = 524288;
const KNOWN_FLAGS: u32 = 4194303;
/// Complete work stops after the forward pass of every update; parameters never change.
const SCOPE_FORWARD: u32 = 4194304;
/// Complete work stops after the backward pass of every update; parameters never change.
const SCOPE_FORWARD_BACKWARD: u32 = 8388608;
const SCOPE_FLAGS: u32 = SCOPE_FORWARD | SCOPE_FORWARD_BACKWARD;
const COMMON_WORDS: usize = 7;
/// Flags each B1 kind accepts; anything else is a malformed request.
pub(super) const MLP_FLAGS: u32 =
    AMSGRAD | SKIP_ZERO_GRAD | UNUSED_PARAMETER | ZERO_GATE | ADAGRAD_CLOCK_OFFSET;
const CLASS_FLAGS: u32 = NESTEROV | CLASS_WEIGHTS | IGNORE_INDEX;

/// Floating-point type the whole run executes in. Only the reference has an F64 shadow.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Precision {
    F32,
    F64Shadow,
}

/// How much of each update a run performs. Every scope reads the same inputs and packs the
/// leading values of the update record, so a shorter scope is a byte-exact slice of the longer
/// one's first update on the same parameters (the timing scopes of one workload).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Scope {
    /// Forward, backward, optimizer step and gradient reset: the complete update.
    Update,
    /// Forward and loss only: the loss and output groups.
    Forward,
    /// Forward and backward with the gradient reset: the update record up to the input
    /// gradients. The optimizer never steps, so every update sees the initial parameters.
    ForwardBackward,
}

impl Scope {
    #[inline]
    const fn flag(self) -> u32 {
        match self {
            Self::Update => 0,
            Self::Forward => SCOPE_FORWARD,
            Self::ForwardBackward => SCOPE_FORWARD_BACKWARD,
        }
    }

    /// Whether the scope packs values of `group`.
    #[inline]
    pub const fn includes(self, group: Group) -> bool {
        match self {
            Self::Update => true,
            Self::Forward => matches!(group, Group::Loss | Group::Output),
            Self::ForwardBackward => matches!(
                group,
                Group::Loss | Group::Flags | Group::Gradient | Group::Output | Group::InputGradient
            ),
        }
    }
}

/// Element type of one workload input.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ElementType {
    F32,
    I64,
    Bool,
}

/// Dtype and shape of one input tensor, in the order the recipe consumes them.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct InputSpec {
    pub element: ElementType,
    pub shape: Vec<usize>,
}

/// Class-index cross entropy over a logits leaf, trained with SGD.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassSpec {
    pub batch: usize,
    pub classes: usize,
    pub weights: bool,
    /// `None` is the LibTorch default, `-100`, on both sides.
    pub ignore_index: Option<i64>,
    pub smoothing: f32,
    pub settings: SgdSettings,
}

/// Workload kind with its configuration.
#[derive(Clone, Debug, PartialEq)]
pub enum Workload {
    Lstm(LstmSpec),
    Gru(GruSpec),
    Rnn(RnnSpec),
    GroupNorm(GroupNormSpec),
    Embedding(EmbeddingSpec),
    Bce(BceSpec),
    Kl(KlSpec),
    Regression(RegressionSpec),
    Mlp(MlpSpec),
    ClassLoss(ClassSpec),
    Cnn(CnnSpec),
    Norm(NormSpec),
    Transformer(TransformerSpec),
}

/// A full comparison run: `steps` updates of one workload.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkloadSpec {
    pub steps: usize,
    pub precision: Precision,
    pub workload: Workload,
}

/// What a decoded attribute vector asks for.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    /// Answers `[ABI]`; proves the running native shim knows this recipe.
    Ping,
    /// The complete update run ([`Scope::Update`]).
    Run(Box<WorkloadSpec>),
    /// A run that stops earlier in each update; never [`Scope::Update`].
    Scoped(Box<WorkloadSpec>, Scope),
}

pub(super) fn push_f32(words: &mut Vec<u32>, values: &[f32]) {
    words.extend(values.iter().map(|value| value.to_bits()));
}

fn size(word: u32) -> usize {
    word as usize
}

/// Words of the stale-shim ping.
pub fn ping_words() -> Vec<u32> {
    vec![OPCODE, ABI, KIND_PING]
}

/// Little-endian bytes of `words`, the attribute payload of a case.
pub fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

impl WorkloadSpec {
    /// The attribute words of the complete update run.
    ///
    /// # Errors
    /// A setup error when the spec sets an option the wire revision cannot carry.
    pub fn to_words(&self) -> Result<Vec<u32>, ValidationError> {
        self.to_scoped_words(Scope::Update)
    }

    /// The attribute words of this run limited to `scope`.
    ///
    /// # Errors
    /// A setup error when the spec sets an option the wire revision cannot carry.
    pub fn to_scoped_words(&self, scope: Scope) -> Result<Vec<u32>, ValidationError> {
        if let Workload::Mlp(mlp) = &self.workload {
            mlp.validate_batches(self.steps)?;
        }

        let (kind, optimizer, flags, tail) = match &self.workload {
            Workload::Lstm(spec) => spec.words(),
            Workload::Gru(spec) => spec.words(),
            Workload::Rnn(spec) => spec.words(),
            Workload::GroupNorm(spec) => spec.words(),
            Workload::Embedding(spec) => spec.words(),
            Workload::Bce(spec) => spec.words(),
            Workload::Kl(spec) => spec.words(),
            Workload::Mlp(mlp) => mlp.words(),
            Workload::Regression(spec) => spec.words(),
            Workload::ClassLoss(class) => class.words(),
            Workload::Cnn(cnn) => cnn.words()?,
            Workload::Norm(norm) => norm.words(),
            Workload::Transformer(transformer) => transformer.words(),
        };

        let precision = u32::from(self.precision == Precision::F64Shadow);
        let mut words = vec![
            OPCODE,
            ABI,
            kind,
            self.steps as u32,
            precision,
            optimizer,
            flags | scope.flag(),
        ];
        words.extend(tail);

        Ok(words)
    }

    /// Every input in consumption order: initial parameters, then per-update data.
    pub fn input_specs(&self) -> Vec<InputSpec> {
        let f32_input = |shape: Vec<usize>| InputSpec {
            element: ElementType::F32,
            shape,
        };

        match &self.workload {
            Workload::Lstm(spec) => spec.input_specs(self.steps),
            Workload::Gru(spec) => spec.input_specs(self.steps),
            Workload::Rnn(spec) => spec.input_specs(self.steps),
            Workload::GroupNorm(spec) => spec.input_specs(self.steps),
            Workload::Embedding(spec) => spec.input_specs(self.steps),
            Workload::Bce(spec) => spec.input_specs(self.steps),
            Workload::Kl(spec) => spec.input_specs(self.steps),
            Workload::Regression(spec) => spec.input_specs(self.steps),
            Workload::Mlp(mlp) => {
                let mut inputs: Vec<InputSpec> = mlp
                    .parameter_shapes()
                    .into_iter()
                    .map(|(_, shape)| f32_input(shape))
                    .collect();

                for step in 0..self.steps {
                    for rows in mlp.batches_at(step) {
                        inputs.push(f32_input(vec![*rows, mlp.widths[0]]));
                        inputs.push(f32_input(vec![*rows, mlp.widths[2]]));
                    }
                }

                inputs
            }
            Workload::Cnn(cnn) => cnn.input_specs(self.steps),
            Workload::Norm(norm) => norm.input_specs(self.steps),
            Workload::Transformer(transformer) => transformer.input_specs(self.steps),
            Workload::ClassLoss(class) => {
                let mut inputs = vec![f32_input(vec![class.batch, class.classes])];

                if class.weights {
                    inputs.push(f32_input(vec![class.classes]));
                }

                for _ in 0..self.steps {
                    inputs.push(InputSpec {
                        element: ElementType::I64,
                        shape: vec![class.batch],
                    });
                }

                inputs
            }
        }
    }
}

impl ClassSpec {
    fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        let mut flags = 0;
        flags |= NESTEROV * u32::from(self.settings.nesterov);
        flags |= CLASS_WEIGHTS * u32::from(self.weights);
        flags |= IGNORE_INDEX * u32::from(self.ignore_index.is_some());

        let ignore = self.ignore_index.map_or(0, |index| index as i32 as u32);
        let mut tail = vec![self.batch as u32, self.classes as u32, ignore];
        push_f32(
            &mut tail,
            &[
                self.smoothing,
                self.settings.learning_rate,
                self.settings.momentum,
            ],
        );

        (KIND_CLASS_LOSS, OPTIMIZER_SGD, flags, tail)
    }

    /// Name and shape of the one parameter, the logits leaf.
    pub fn parameter_shapes(&self) -> Vec<(String, Vec<usize>)> {
        vec![("logits".to_owned(), vec![self.batch, self.classes])]
    }
}

/// Sequential reader over the words after the common header.
pub(super) struct Cursor<'a> {
    words: &'a GraphWords,
    next: usize,
}

impl Cursor<'_> {
    pub(super) fn word(&mut self) -> Result<u32, ValidationError> {
        let word = self.words.get(self.next)?;
        self.next += 1;
        Ok(word)
    }

    pub(super) fn count(&mut self) -> Result<usize, ValidationError> {
        self.word().map(size)
    }

    pub(super) fn real(&mut self) -> Result<f32, ValidationError> {
        self.word().map(f32::from_bits)
    }
}

impl Request {
    /// Decodes and validates attribute words; every word must be consumed.
    pub fn decode(words: &GraphWords) -> Result<Self, ValidationError> {
        if words.get(0)? != OPCODE {
            return Err(ValidationError::setup("not a workload opcode"));
        }
        if words.get(1)? != ABI {
            return Err(ValidationError::setup(
                "workload wire revision differs from this build",
            ));
        }

        let kind = words.get(2)?;
        if kind == KIND_PING {
            return if words.len() == 3 {
                Ok(Self::Ping)
            } else {
                Err(ValidationError::setup("ping carries no further words"))
            };
        }

        let steps = size(words.get(3)?);

        let precision = match words.get(4)? {
            0 => Precision::F32,
            1 => Precision::F64Shadow,
            _ => return Err(ValidationError::setup("unknown workload precision")),
        };

        let (optimizer, all_flags) = (words.get(5)?, words.get(6)?);
        let flags = all_flags & !SCOPE_FLAGS;

        if steps < MINIMUM_STEPS || flags & !KNOWN_FLAGS != 0 {
            return Err(ValidationError::setup(
                "a workload needs at least three updates and known flags",
            ));
        }

        let scope = match all_flags & SCOPE_FLAGS {
            0 => Scope::Update,
            SCOPE_FORWARD => Scope::Forward,
            SCOPE_FORWARD_BACKWARD => Scope::ForwardBackward,
            _ => return Err(ValidationError::setup("a workload has one timing scope")),
        };

        let mut cursor = Cursor {
            words,
            next: COMMON_WORDS,
        };

        let workload = match (kind, optimizer) {
            (KIND_LSTM, OPTIMIZER_SGD) => Workload::Lstm(LstmSpec::decode(&mut cursor, flags)?),
            (KIND_GRU, OPTIMIZER_SGD) => Workload::Gru(GruSpec::decode(&mut cursor, flags)?),
            (KIND_RNN, OPTIMIZER_SGD) => Workload::Rnn(RnnSpec::decode(&mut cursor, flags)?),
            (KIND_GROUP_NORM, OPTIMIZER_SGD) => {
                Workload::GroupNorm(GroupNormSpec::decode(&mut cursor, flags)?)
            }
            (KIND_EMBEDDING, OPTIMIZER_SGD) => {
                Workload::Embedding(EmbeddingSpec::decode(&mut cursor, flags)?)
            }
            (KIND_BCE, OPTIMIZER_SGD) => Workload::Bce(BceSpec::decode(&mut cursor, flags)?),
            (KIND_KL, OPTIMIZER_SGD) => Workload::Kl(KlSpec::decode(&mut cursor, flags)?),
            (KIND_REGRESSION, OPTIMIZER_SGD) => {
                Workload::Regression(RegressionSpec::decode(&mut cursor, flags)?)
            }
            (
                KIND_MLP | KIND_MLP_BATCH_SCHEDULE,
                OPTIMIZER_ADAMW | OPTIMIZER_RMSPROP | OPTIMIZER_ADAGRAD,
            ) => Workload::Mlp(MlpSpec::decode(
                &mut cursor,
                (flags, optimizer),
                (kind == KIND_MLP_BATCH_SCHEDULE).then_some(steps),
            )?),
            (KIND_CLASS_LOSS, OPTIMIZER_SGD) => {
                Workload::ClassLoss(decode_class(&mut cursor, flags)?)
            }
            (KIND_CNN, OPTIMIZER_SGD) => Workload::Cnn(CnnSpec::decode(&mut cursor, flags)?),
            (KIND_NORM, OPTIMIZER_SGD) => Workload::Norm(NormSpec::decode(&mut cursor, flags)?),
            (KIND_TRANSFORMER, OPTIMIZER_ADAM | OPTIMIZER_ADAMW) => Workload::Transformer(
                TransformerSpec::decode(&mut cursor, (flags, optimizer == OPTIMIZER_ADAM))?,
            ),
            _ => {
                return Err(ValidationError::setup(
                    "unknown workload kind or optimizer for it",
                ));
            }
        };

        if cursor.next != words.len() {
            return Err(ValidationError::setup(
                "workload attributes carry trailing words",
            ));
        }

        let spec = WorkloadSpec {
            steps,
            precision,
            workload,
        };

        if scope == Scope::Update {
            return Ok(Self::Run(Box::new(spec)));
        }

        Ok(Self::Scoped(Box::new(spec), scope))
    }
}

fn decode_class(cursor: &mut Cursor<'_>, flags: u32) -> Result<ClassSpec, ValidationError> {
    if flags & !CLASS_FLAGS != 0 {
        return Err(ValidationError::setup(
            "flag does not belong to the class-loss workload",
        ));
    }

    let (batch, classes) = (cursor.count()?, cursor.count()?);
    let ignore = cursor.word()? as i32;
    let smoothing = cursor.real()?;

    let settings = SgdSettings {
        learning_rate: cursor.real()?,
        momentum: cursor.real()?,
        nesterov: flags & NESTEROV != 0,
    };

    if batch == 0 || classes == 0 {
        return Err(ValidationError::setup(
            "a class-loss workload has no empty axis",
        ));
    }

    Ok(ClassSpec {
        batch,
        classes,
        weights: flags & CLASS_WEIGHTS != 0,
        ignore_index: (flags & IGNORE_INDEX != 0).then_some(i64::from(ignore)),
        smoothing,
        settings,
    })
}
