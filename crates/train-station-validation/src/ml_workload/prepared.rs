//! Prepared non-MLP updates, with construction and reset outside the warm boundary.

use train_station::Tensor;

use super::{Precision, Request, Runner, Scope, Session, Workload, WorkloadSpec};
use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(crate) struct Prepared {
    spec: WorkloadSpec,
    inputs: Vec<Tensor>,
    session: Session,
    records: Option<Vec<f32>>,
}

impl Prepared {
    pub(crate) fn new(inputs: &[Tensor], words: &GraphWords) -> Result<Self, ValidationError> {
        let Request::Run(spec) = Request::decode(words)? else {
            return Err(ValidationError::setup(
                "prepared workload requires complete updates",
            ));
        };

        if spec.precision != Precision::F32 || matches!(spec.workload, Workload::Mlp(_)) {
            return Err(ValidationError::setup(
                "prepared non-MLP workload requires F32",
            ));
        }

        let session = Session::new(&spec, inputs)?;

        Ok(Self {
            spec: *spec,
            inputs: inputs.to_vec(),
            session,
            records: None,
        })
    }

    pub(crate) fn reset(&mut self) -> Result<(), ValidationError> {
        self.records = None;
        self.session = Session::with_scope(&self.spec, Scope::Update, &self.inputs)?;
        Ok(())
    }

    pub(crate) fn invoke(&mut self, capture: bool) -> Result<(), ValidationError> {
        let mut records = capture.then(|| Vec::with_capacity(self.spec.pack_len()));
        for _ in 0..self.spec.steps {
            let update = self.session.update_recorded(capture)?;
            if let Some(records) = &mut records {
                records.extend(update);
            }
        }

        for tensor in self.publications() {
            tensor.eval().map_err(operation_error)?;
        }

        self.records = records;
        Ok(())
    }

    pub(crate) fn publications(&self) -> Vec<Tensor> {
        match &self.session.runner {
            Runner::Lstm(run) => run.publications(),
            Runner::Gru(run) => run.publications(),
            Runner::Rnn(run) => run.publications(),
            Runner::GroupNorm(run) => run.publications(),
            Runner::Embedding(run) => run.publications(),
            Runner::Bce(run) => run.publications(),
            Runner::Kl(run) => run.publications(),
            Runner::ClassLoss(run) => run.publications(),
            Runner::Regression(run) => run.publications(),
            Runner::Cnn(run) => run.publications(),
            Runner::Norm(run) => run.publications(),
            Runner::Transformer(run) => run.publications(),
            Runner::Mlp(_) => unreachable!("non-MLP workload checked at construction"),
        }
    }

    pub(crate) fn observe(&self) -> Result<Tensor, ValidationError> {
        let records = self.records.as_ref().ok_or_else(|| {
            ValidationError::setup("prepared workload observation requires a captured invocation")
        })?;
        Tensor::from_iter(records.iter().copied(), &[records.len()]).map_err(operation_error)
    }
}
