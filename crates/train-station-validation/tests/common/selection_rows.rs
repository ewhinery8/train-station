//! Fixture construction and worker plumbing for the selection comparison rows.

use std::path::Path;

use train_station::ErrorKind;
use train_station_validation::worker::{
    EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits, RunKind, WorkerOutcome,
    WorkerRole, WorkerSettings,
};
use train_station_validation::{
    CaseRequest, Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

use crate::common::f32_bytes;

/// One fixture input: stored bytes and the view over them.
pub struct Input {
    pub dtype: &'static str,
    pub base_shape: Vec<usize>,
    pub bytes: Vec<u8>,
    pub view_shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub offset: usize,
    pub recipe: ViewRecipe,
    pub tracked: bool,
}

/// What a row asserts about both workers.
#[derive(Clone, Copy, Debug)]
pub enum Expect {
    /// Same output shape and bytes, and the same gradient bytes when seeded.
    Values,
    /// Both fail with this operation error kind.
    Error(ErrorKind),
}

pub struct Case {
    pub name: &'static str,
    pub operation: &'static str,
    pub attributes: Vec<u8>,
    pub inputs: Vec<Input>,
    pub seed: Option<(Vec<usize>, Vec<f32>)>,
    pub expect: Expect,
}

pub struct Observed {
    pub shape: Vec<u64>,
    pub values: Vec<u8>,
    pub grads: Vec<(Vec<u64>, Vec<u8>)>,
}

pub enum Outcome {
    Done(Observed),
    Failed {
        kind: Option<ErrorKind>,
        message: String,
        atomic: bool,
    },
}

pub fn row(name: &'static str, operation: &'static str, body: (Vec<u8>, Vec<Input>)) -> Case {
    let (attributes, inputs) = body;
    Case {
        name,
        operation,
        attributes,
        inputs,
        seed: None,
        expect: Expect::Values,
    }
}

impl Case {
    pub fn seeded(mut self, shape: &[usize], values: Vec<f32>) -> Self {
        self.seed = Some((shape.to_vec(), values));
        self
    }

    pub fn fails(mut self, kind: ErrorKind) -> Self {
        self.expect = Expect::Error(kind);
        self
    }
}

fn packed_strides(shape: &[usize], width: isize) -> Vec<isize> {
    let mut strides = vec![width; shape.len()];
    let mut next = width;
    for axis in (0..shape.len()).rev() {
        strides[axis] = next;
        next *= isize::try_from(shape[axis]).unwrap_or(0);
    }

    strides
}

fn packed(stored: (&'static str, isize, bool), shape: &[usize], bytes: Vec<u8>) -> Input {
    let (dtype, width, tracked) = stored;
    Input {
        dtype,
        base_shape: shape.to_vec(),
        bytes,
        view_shape: shape.to_vec(),
        strides: packed_strides(shape, width),
        offset: 0,
        recipe: ViewRecipe::Identity,
        tracked,
    }
}

pub fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A tracked F32 leaf.
pub fn f32_in(shape: &[usize], values: &[f32]) -> Input {
    packed(("f32", 4, true), shape, f32_bytes(values))
}

/// A F32 input with no gradient edge (a wrong-dtype index or mask).
pub fn f32_plain(shape: &[usize], values: &[f32]) -> Input {
    packed(("f32", 4, false), shape, f32_bytes(values))
}

pub fn i64_in(shape: &[usize], values: &[i64]) -> Input {
    packed(("i64", 8, false), shape, i64_bytes(values))
}

pub fn bool_in(shape: &[usize], values: &[u8]) -> Input {
    packed(("bool", 1, false), shape, values.to_vec())
}

/// The `[cols, rows]` transpose of a stored `[rows, cols]` base.
fn transposed(stored: (&'static str, isize), base: ((usize, usize), Vec<u8>)) -> Input {
    let (dtype, width) = stored;
    let ((rows, cols), bytes) = base;
    Input {
        dtype,
        base_shape: vec![rows, cols],
        bytes,
        view_shape: vec![cols, rows],
        strides: vec![width, width * cols as isize],
        offset: 0,
        recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        tracked: dtype == "f32",
    }
}

pub fn f32_transposed(base: (usize, usize), values: &[f32]) -> Input {
    transposed(("f32", 4), (base, f32_bytes(values)))
}

pub fn i64_transposed(base: (usize, usize), values: &[i64]) -> Input {
    transposed(("i64", 8), (base, i64_bytes(values)))
}

pub fn bool_transposed(base: (usize, usize), values: &[u8]) -> Input {
    transposed(("bool", 1), (base, values.to_vec()))
}

/// Elements `span` of a stored I64 vector: a view with an offset.
pub fn i64_sliced(values: &[i64], span: (usize, usize)) -> Input {
    let (start, end) = span;
    Input {
        dtype: "i64",
        base_shape: vec![values.len()],
        bytes: i64_bytes(values),
        view_shape: vec![end - start],
        strides: vec![8],
        offset: start * 8,
        recipe: ViewRecipe::Slice { dim: 0, start, end },
        tracked: false,
    }
}

/// One Bool element expanded to `len` positions: a view with stride zero.
pub fn bool_expanded(value: u8, len: usize) -> Input {
    Input {
        dtype: "bool",
        base_shape: vec![1],
        bytes: vec![value],
        view_shape: vec![len],
        strides: vec![0],
        offset: 0,
        recipe: ViewRecipe::Expand { shape: vec![len] },
        tracked: false,
    }
}

pub fn words(values: &[i64]) -> Vec<u8> {
    i64_bytes(values)
}

pub fn ramp(count: usize) -> Vec<f32> {
    (0..count).map(|index| 1.0 + index as f32 * 0.5).collect()
}

pub fn seed(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| 0.25 + (index % 7) as f32 * 0.125)
        .collect()
}

fn fixture(inputs: &[Input]) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (index, input) in inputs.iter().enumerate() {
        let id = format!("input{index}");
        bases.push(StorageBase::typed(
            &id,
            input.dtype,
            (input.base_shape.clone(), input.bytes.clone()),
        ));
        tensors.push(FixtureTensor::new(
            id.clone(),
            TensorLayout {
                shape: input.view_shape.clone(),
                byte_strides: input.strides.clone(),
                byte_offset: input.offset,
            },
            TensorIdentity {
                base_id: id,
                leaf_id: input.tracked.then(|| format!("leaf{index}")),
                view_recipe: input.recipe.clone(),
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn request(case: &Case, limits: ProtocolLimits) -> CaseRequest {
    let mut built = CaseRequest::new(
        case.name,
        (case.operation, "1.0.0"),
        (
            case.attributes.clone(),
            fixture(&case.inputs).encode_with(limits).expect("fixture"),
        ),
    )
    .with_run_kind(if case.seed.is_some() {
        RunKind::Vjp
    } else {
        RunKind::Forward
    });

    if let Some((shape, values)) = &case.seed {
        built = built.with_seed(EncodedTensor::new(
            shape.iter().map(|dim| *dim as u64).collect(),
            f32_bytes(values),
        ));
    }

    built
}

pub fn run(worker: &mut IsolatedWorker, case: &Case, limits: ProtocolLimits) -> Outcome {
    match worker.execute(&request(case, limits)).expect(case.name) {
        WorkerOutcome::Outputs(outputs) => Outcome::Done(observed(&outputs, Vec::new())),
        WorkerOutcome::Checked { outputs, grads, .. } => Outcome::Done(observed(&outputs, grads)),
        WorkerOutcome::Failure {
            operation_kind,
            message,
            mutation_atomic,
            ..
        } => Outcome::Failed {
            kind: operation_kind,
            message,
            atomic: mutation_atomic,
        },
        other => panic!("{} outcome {other:?}", case.name),
    }
}

fn observed(outputs: &[EncodedTensor], grads: Vec<GradSlot>) -> Observed {
    let output = outputs.first();
    Observed {
        shape: output
            .map(|tensor| tensor.shape().to_vec())
            .unwrap_or_default(),
        values: output
            .map(|tensor| tensor.bytes().to_vec())
            .unwrap_or_default(),
        grads: grads
            .into_iter()
            .map(|slot| match slot {
                GradSlot::Defined(tensor) => (tensor.shape().to_vec(), tensor.bytes().to_vec()),
                GradSlot::Unused => (Vec::new(), Vec::new()),
            })
            .collect(),
    }
}

/// Spawns a worker whose frames may be up to `limits.max_frame()` bytes.
pub fn worker(path: &Path, role: WorkerRole, limits: ProtocolLimits) -> IsolatedWorker {
    let settings =
        WorkerSettings::new(1, MathMode::Strict, limits).with_timeout_milliseconds(300_000);
    crate::common::worker(path, role, settings)
}
