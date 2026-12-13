//! Whole-workload comparison against LibTorch (release acceptance item 3): a short training run
//! composed from the examples' blocks, losses and optimizers, packed into one F32 vector.
//!
//! Rides the existing `graph_probe` opcode 19, including complete four-update F32 MLP/CNN/transformer
//! timing; there is no separate catalog or ledger row. The native recipe composes ATen operations
//! and `torch::optim`, so the two sides share data and a layout table, never a program.
mod bce;
mod bce_spec;
pub mod budget;
mod cnn;
mod cnn_spec;
mod embedding;
mod embedding_spec;
mod group_norm;
mod group_norm_spec;
mod gru;
mod gru_spec;
mod kl;
mod kl_spec;
mod layout;
mod loss;
mod lstm;
mod lstm_spec;
mod mlp;
pub(crate) use mlp::Prepared as PreparedMlp;
mod mlp_spec;
mod norm;
mod norm_spec;
mod prepared;
pub(crate) use prepared::Prepared as PreparedWorkload;
mod regression;
mod regression_spec;
mod rnn;
mod rnn_spec;
mod spec;
mod transformer;
mod transformer_spec;

use train_station::{BOOL_DTYPE, F32_DTYPE, I64_DTYPE, Tensor};
use train_station_examples::ExampleError;

pub use bce_spec::BceSpec;
pub use cnn_spec::{CnnSpec, ConvLayer, DroppedPoolingOption, PoolLayer};
pub use embedding_spec::{EmbeddingFault, EmbeddingSpec};
pub use group_norm_spec::{GroupNormFault, GroupNormSpec};
pub use gru_spec::{GruFault, GruSpec};
pub use kl_spec::{KlFault, KlReduction, KlSpec};
pub use layout::{Group, Segment};
pub use lstm_spec::{LstmFault, LstmSpec};
pub use norm_spec::{DropoutSpec, NormInput, NormSpec};
pub use regression_spec::{LossReduction, RegressionLoss, RegressionSpec};
pub use rnn_spec::{RnnFault, RnnSpec};
pub use spec::{
    ABI, ClassSpec, ElementType, InputSpec, MlpOptimizer, MlpSpec, OPCODE, Precision, Request,
    Scope, Workload, WorkloadSpec, ping_words, words_to_bytes,
};
pub use transformer_spec::{GATE_LENGTH, MaskKind, TiedTableFault, TransformerSpec};

use crate::contract::{GraphWords, operation_error};
use crate::{ValidationError, ValidationErrorKind};

fn lift(error: ExampleError) -> ValidationError {
    match error {
        ExampleError::Tensor(error) => operation_error(error),
        other => ValidationError::new(ValidationErrorKind::Setup, other.to_string()),
    }
}

/// Appends the values of one update in layout order.
struct Packer {
    values: Vec<f32>,
    capture: bool,
}

impl Default for Packer {
    fn default() -> Self {
        Self::with_capture(true)
    }
}

impl Packer {
    fn with_capture(capture: bool) -> Self {
        Self {
            values: Vec::new(),
            capture,
        }
    }

    fn push(&mut self, values: &[f32]) {
        if self.capture {
            self.values.extend_from_slice(values);
        }
    }

    fn push_tensors(&mut self, tensors: &[Tensor]) -> Result<(), ValidationError> {
        if !self.capture {
            for tensor in tensors {
                tensor.eval().map_err(operation_error)?;
            }
            return Ok(());
        }

        for tensor in tensors {
            self.values
                .extend(tensor.to_vec::<f32>().map_err(operation_error)?);
        }

        Ok(())
    }

    /// The defined flag of every parameter, then every gradient (zeros where absent).
    fn push_gradients(
        &mut self,
        parameters: &[Tensor],
        gradients: &[Option<Tensor>],
    ) -> Result<(), ValidationError> {
        if !self.capture {
            for gradient in gradients.iter().flatten() {
                gradient.eval().map_err(operation_error)?;
            }
            return Ok(());
        }

        self.values.extend(
            gradients
                .iter()
                .map(|gradient| f32::from(gradient.is_some())),
        );

        for (parameter, gradient) in parameters.iter().zip(gradients) {
            match gradient {
                Some(tensor) => self
                    .values
                    .extend(tensor.to_vec::<f32>().map_err(operation_error)?),
                None => self
                    .values
                    .resize(self.values.len() + parameter.numel(), 0.0),
            }
        }

        Ok(())
    }

    fn finish(self) -> Vec<f32> {
        self.values
    }
}

enum Runner {
    Lstm(lstm::Run),
    Gru(gru::Run),
    Rnn(rnn::Run),
    GroupNorm(group_norm::Run),
    Embedding(embedding::Run),
    Bce(bce::Run),
    Kl(kl::Run),
    Mlp(mlp::Run),
    ClassLoss(loss::Run),
    Regression(regression::Run),
    Cnn(cnn::Run),
    Norm(norm::Run),
    Transformer(transformer::Run),
}

/// A workload in progress: the examples' store, blocks and optimizer, updated one step at a
/// time (the shape a later timing scope can drive without re-decoding).
pub struct Session {
    runner: Runner,
    scope: Scope,
    steps: usize,
    step: usize,
}

impl Session {
    /// Builds the candidate network from the imported values. `inputs` must match
    /// [`WorkloadSpec::input_specs`] in count, dtype and shape.
    ///
    /// # Errors
    /// A setup error when the spec asks for the F64 shadow (the examples are F32) or an input
    /// disagrees with the spec.
    pub fn new(spec: &WorkloadSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        Self::with_scope(spec, Scope::Update, inputs)
    }

    /// Like [`Session::new`], but every update stops at the end of `scope`.
    ///
    /// # Errors
    /// As [`Session::new`], and a setup error when the workload has no shorter scope yet
    /// (only the MLP does).
    pub fn with_scope(
        spec: &WorkloadSpec,
        scope: Scope,
        inputs: &[Tensor],
    ) -> Result<Self, ValidationError> {
        if scope != Scope::Update && !matches!(spec.workload, Workload::Mlp(_)) {
            return Err(ValidationError::setup(
                "only the MLP workload has a shorter timing scope",
            ));
        }

        if spec.precision != Precision::F32 {
            return Err(ValidationError::setup("the candidate has no F64 shadow"));
        }

        if let Workload::Mlp(mlp) = &spec.workload {
            mlp.validate_batches(spec.steps)?;
        }

        check_inputs(&spec.input_specs(), inputs)?;

        let runner = match &spec.workload {
            Workload::Lstm(spec) => Runner::Lstm(lstm::Run::new(spec, inputs)?),
            Workload::Gru(spec) => Runner::Gru(gru::Run::new(spec, inputs)?),
            Workload::Rnn(spec) => Runner::Rnn(rnn::Run::new(spec, inputs)?),
            Workload::GroupNorm(spec) => Runner::GroupNorm(group_norm::Run::new(spec, inputs)?),
            Workload::Embedding(spec) => Runner::Embedding(embedding::Run::new(spec, inputs)?),
            Workload::Bce(spec) => Runner::Bce(bce::Run::new(spec, inputs)?),
            Workload::Kl(spec) => Runner::Kl(kl::Run::new(spec, inputs)?),
            Workload::Mlp(mlp) => Runner::Mlp(mlp::Run::new(mlp, inputs)?),
            Workload::ClassLoss(class) => Runner::ClassLoss(loss::Run::new(class, inputs)?),
            Workload::Regression(spec) => Runner::Regression(regression::Run::new(spec, inputs)?),
            Workload::Cnn(cnn) => Runner::Cnn(cnn::Run::new(cnn, inputs)?),
            Workload::Norm(norm) => Runner::Norm(norm::Run::new(norm, inputs)?),
            Workload::Transformer(transformer) => {
                Runner::Transformer(transformer::Run::new(transformer, inputs)?)
            }
        };

        Ok(Self {
            runner,
            scope,
            steps: spec.steps,
            step: 0,
        })
    }

    /// Runs the next update and returns its values in layout order.
    ///
    /// # Errors
    /// The operation error of a failing step, or a setup error after the last update.
    pub fn update(&mut self) -> Result<Vec<f32>, ValidationError> {
        self.update_recorded(true)
    }

    fn update_recorded(&mut self, capture: bool) -> Result<Vec<f32>, ValidationError> {
        if self.step == self.steps {
            return Err(ValidationError::setup("the workload has no further update"));
        }

        let values = match &mut self.runner {
            Runner::Lstm(run) => run.update(self.step, capture)?,
            Runner::Gru(run) => run.update(self.step, capture)?,
            Runner::Rnn(run) => run.update(self.step, capture)?,
            Runner::GroupNorm(run) => run.update(self.step, capture)?,
            Runner::Embedding(run) => run.update(self.step, capture)?,
            Runner::Bce(run) => run.update(self.step, capture)?,
            Runner::Kl(run) => run.update(self.step, capture)?,
            Runner::Mlp(run) => run.update(self.step, self.scope)?,
            Runner::ClassLoss(run) => run.update(self.step, capture)?,
            Runner::Regression(run) => run.update(self.step, capture)?,
            Runner::Cnn(run) => run.update(self.step, capture)?,
            Runner::Norm(run) => run.update((self.step, self.step + 1 == self.steps), capture)?,
            Runner::Transformer(run) => run.update(self.step, capture)?,
        };

        self.step += 1;
        Ok(values)
    }
}

fn check_inputs(expected: &[InputSpec], inputs: &[Tensor]) -> Result<(), ValidationError> {
    if expected.len() != inputs.len() {
        return Err(ValidationError::setup(
            "workload input count differs from the spec",
        ));
    }
    for (want, have) in expected.iter().zip(inputs) {
        let dtype = match want.element {
            ElementType::F32 => &F32_DTYPE,
            ElementType::I64 => &I64_DTYPE,
            ElementType::Bool => &BOOL_DTYPE,
        };

        if have.dtype().identity() != dtype.identity() || have.shape() != want.shape.as_slice() {
            return Err(ValidationError::setup(
                "workload input dtype or shape differs from the spec",
            ));
        }
    }

    Ok(())
}

/// Runs every update and concatenates the records: the output of the recipe.
///
/// # Errors
/// See [`Session::new`] and [`Session::update`].
pub fn pack(spec: &WorkloadSpec, inputs: &[Tensor]) -> Result<Vec<f32>, ValidationError> {
    pack_scope(spec, Scope::Update, inputs)
}

/// Runs every update to the end of `scope` and concatenates the records.
///
/// # Errors
/// See [`Session::with_scope`] and [`Session::update`].
pub fn pack_scope(
    spec: &WorkloadSpec,
    scope: Scope,
    inputs: &[Tensor],
) -> Result<Vec<f32>, ValidationError> {
    let mut session = Session::with_scope(spec, scope, inputs)?;
    let mut values = Vec::with_capacity(spec.scope_len(scope));

    for _ in 0..spec.steps {
        values.extend(session.update()?);
    }

    Ok(values)
}

/// The `graph_probe` arm: decodes the words and returns the ping or the packed trace.
pub(crate) fn apply(words: &GraphWords, inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let values = match Request::decode(words)? {
        Request::Ping => vec![ABI as f32],
        Request::Run(spec) => pack(&spec, inputs)?,
        Request::Scoped(spec, scope) => pack_scope(&spec, scope, inputs)?,
    };
    Tensor::from_iter(values.iter().copied(), &[values.len()]).map_err(operation_error)
}

#[cfg(test)]
mod tests;
