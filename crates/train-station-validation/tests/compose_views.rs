//! Stack, concatenate, select, unfold, compact, index and set_index against LibTorch 2.14.
//!
//! Compact has no LibTorch operation. The reference recipe is `contiguous`,
//! so this compares values and the identity gradient. Exact capacity is a
//! crate unit test.

mod common;
#[path = "compose_views/index_rows.rs"]
mod index_rows;

use train_station_validation::worker::{
    EncodedTensor, GradSlot, IsolatedWorker, RunKind, WorkerOutcome, WorkerRole, WorkerSettings,
};
use train_station_validation::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

use common::{candidate_bin, f32_bytes, reference_bin, worker};

#[test]
fn compose_values_and_gradients_match_libtorch() {
    let mut candidate = worker(
        &candidate_bin(),
        WorkerRole::Candidate,
        WorkerSettings::DEFAULT,
    );
    let mut reference = worker(
        &reference_bin(),
        WorkerRole::Reference,
        WorkerSettings::DEFAULT,
    );

    let mut passed = 0u32;
    for case in cases() {
        let got = run(&mut candidate, &case);
        let expect = run(&mut reference, &case);
        assert_eq!(got.shape, expect.shape, "{} shape", case.name);
        assert_eq!(got.values, expect.values, "{} values", case.name);
        assert_eq!(got.grads, expect.grads, "{} gradients", case.name);
        passed += 1;
    }

    assert_eq!(passed, 41);

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

struct Case {
    name: &'static str,
    operation: &'static str,
    attributes: Vec<u8>,
    inputs: Vec<Input>,
    seed: Option<(&'static [usize], &'static [f32])>,
}

struct Input {
    dtype: &'static str,
    base_shape: &'static [usize],
    bytes: Vec<u8>,
    view_shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    recipe: ViewRecipe,
    tracked: bool,
}

struct Observed {
    shape: Vec<u64>,
    values: Vec<u8>,
    grads: Vec<(Vec<u64>, Vec<u8>)>,
}

fn cases() -> Vec<Case> {
    let mut cases = vec![
        row(
            "stack-dim0",
            "stack",
            words(&[0]),
            vec![f32_row(&[2], &[1.0, 2.0]), f32_row(&[2], &[3.0, 4.0])],
            Some((&[2, 2], &[1.0, 1.0, 1.0, 1.0])),
        ),
        row(
            "stack-last",
            "stack",
            words(&[-1]),
            vec![f32_row(&[2], &[1.0, 2.0]), f32_row(&[2], &[3.0, 4.0])],
            Some((&[2, 2], &[1.0, 1.0, 1.0, 1.0])),
        ),
        row(
            "concatenate",
            "concatenate",
            words(&[0]),
            vec![f32_row(&[2], &[1.0, 2.0]), f32_row(&[1], &[3.0])],
            Some((&[3], &[1.0, 1.0, 1.0])),
        ),
        row(
            "concatenate-empty-axis",
            "concatenate",
            words(&[0]),
            vec![f32_row(&[0], &[]), f32_row(&[1], &[7.0])],
            Some((&[1], &[1.0])),
        ),
        row(
            "select-negative",
            "select",
            words(&[0, -1]),
            vec![f32_row(&[2, 2], &[1.0, 2.0, 3.0, 4.0])],
            Some((&[2], &[1.0, 1.0])),
        ),
        row(
            "unfold-width-three",
            "unfold",
            words(&[0, 3, 1]),
            vec![f32_row(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0])],
            Some((&[3, 3], &[1.0; 9])),
        ),
        row(
            "compact-values",
            "compact",
            Vec::new(),
            vec![f32_row(&[4], &[1.0, -2.0, 3.0, 0.5])],
            Some((&[4], &[1.0, 1.0, 1.0, 1.0])),
        ),
        row(
            "index-step-two",
            "index",
            spec_words(&[[1, OMIT, OMIT, 2]]),
            vec![f32_row(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0])],
            Some((&[3], &[1.0, 1.0, 1.0])),
        ),
        row(
            "index-ellipsis",
            "index",
            spec_words(&[[2, 0, 0, 0], [0, -1, 0, 0]]),
            vec![f32_row(&[2, 3, 4], &CUBE)],
            Some((&[2, 3], &[1.0; 6])),
        ),
        row(
            "index-newaxis",
            "index",
            spec_words(&[[1, OMIT, OMIT, 1], [3, 0, 0, 0], [1, OMIT, OMIT, 1]]),
            vec![f32_row(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
            Some((&[2, 1, 3], &[1.0; 6])),
        ),
        row(
            "index-empty",
            "index",
            spec_words(&[[1, 1, 1, 1]]),
            vec![f32_row(&[4], &[1.0, 2.0, 3.0, 4.0])],
            Some((&[0], &[])),
        ),
        row(
            "set-index-replace",
            "set_index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![
                f32_row(&[4], &[0.0, 1.0, 2.0, 3.0]),
                f32_row(&[2], &[10.0, 20.0]),
            ],
            Some((&[4], &[1.0, 1.0, 1.0, 1.0])),
        ),
        row(
            "set-index-broadcast",
            "set_index",
            spec_words(&[[1, OMIT, OMIT, 1], [1, 1, OMIT, 1]]),
            vec![
                f32_row(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                f32_row(&[2], &[7.0, 8.0]),
            ],
            None,
        ),
    ];

    cases.extend(layout_cases());
    cases.extend(index_rows::index_rows());
    cases.extend(index_rows::set_index_rows());

    cases
}

const ONES: [f32; 12] = [1.0; 12];
const OMIT: i64 = i64::MIN;
const CUBE: [f32; 24] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
];

fn layout_cases() -> Vec<Case> {
    vec![
        row(
            "stack-transposed",
            "stack",
            words(&[0]),
            vec![
                transposed([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                transposed([7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
            ],
            Some((&[2, 3, 2], &ONES)),
        ),
        row(
            "stack-expanded",
            "stack",
            words(&[0]),
            vec![expanded([1.0, 2.0]), expanded([3.0, 4.0])],
            Some((&[2, 3, 2], &ONES)),
        ),
        row(
            "concatenate-transposed",
            "concatenate",
            words(&[0]),
            vec![
                transposed([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                transposed([7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
            ],
            Some((&[6, 2], &ONES)),
        ),
        row(
            "concatenate-expanded",
            "concatenate",
            words(&[0]),
            vec![expanded([1.0, 2.0]), expanded([3.0, 4.0])],
            Some((&[6, 2], &ONES)),
        ),
        row(
            "unfold-nonuniform",
            "unfold",
            words(&[0, 3, 1]),
            vec![f32_row(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0])],
            Some((&[3, 3], &[1.0, 0.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0])),
        ),
        row(
            "unfold-offset",
            "unfold",
            words(&[0, 3, 1]),
            vec![offset_line()],
            Some((&[3, 3], &[1.0, 0.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0])),
        ),
        row(
            "unfold-empty",
            "unfold",
            words(&[0, 0, 1]),
            vec![f32_row(&[0], &[])],
            Some((&[1, 0], &[])),
        ),
        row(
            "compact-empty",
            "compact",
            Vec::new(),
            vec![f32_row(&[0], &[])],
            Some((&[0], &[])),
        ),
        row(
            "stack-i64",
            "stack",
            words(&[0]),
            vec![
                wide_i64(&[16_777_217, -16_777_217]),
                wide_i64(&[16_777_219, 4]),
            ],
            None,
        ),
        row(
            "concatenate-bool",
            "concatenate",
            words(&[0]),
            vec![bool_row(&[2], &[1, 0]), bool_row(&[1], &[1])],
            None,
        ),
        row(
            "unfold-transposed",
            "unfold",
            words(&[0, 2, 1]),
            vec![transposed([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])],
            Some((&[2, 2, 2], &[1.0, 0.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0])),
        ),
    ]
}

#[expect(
    clippy::too_many_arguments,
    reason = "fixture rows keep operation, operands and cotangent explicit"
)]
fn row(
    name: &'static str,
    operation: &'static str,
    attributes: Vec<u8>,
    inputs: Vec<Input>,
    seed: Option<(&'static [usize], &'static [f32])>,
) -> Case {
    Case {
        name,
        operation,
        attributes,
        inputs,
        seed,
    }
}

fn run(worker: &mut IsolatedWorker, case: &Case) -> Observed {
    let request = request(case);
    match worker.execute(&request).expect(case.name) {
        WorkerOutcome::Outputs(outputs) => observed(&outputs, Vec::new()),
        WorkerOutcome::Checked { outputs, grads, .. } => observed(&outputs, grads),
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

fn request(case: &Case) -> train_station_validation::CaseRequest {
    let mut built = train_station_validation::CaseRequest::new(
        case.name,
        (case.operation, "1.0.0"),
        (
            case.attributes.clone(),
            fixture(&case.inputs).encode().expect("fixture"),
        ),
    )
    .with_run_kind(if case.seed.is_some() {
        RunKind::Vjp
    } else {
        RunKind::Forward
    });

    if let Some((shape, values)) = case.seed {
        built = built.with_seed(EncodedTensor::new(
            shape.iter().map(|dim| *dim as u64).collect(),
            f32_bytes(values),
        ));
    }

    built
}

fn fixture(inputs: &[Input]) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (index, input) in inputs.iter().enumerate() {
        let id = format!("input{index}");
        bases.push(StorageBase::typed(
            &id,
            input.dtype,
            (input.base_shape.to_vec(), input.bytes.clone()),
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

fn f32_row(shape: &'static [usize], values: &'static [f32]) -> Input {
    Input {
        dtype: "f32",
        base_shape: shape,
        bytes: f32_bytes(values),
        view_shape: shape.to_vec(),
        strides: packed_strides(shape, 4),
        offset: 0,
        recipe: ViewRecipe::Identity,
        tracked: true,
    }
}

fn transposed(values: [f32; 6]) -> Input {
    Input {
        dtype: "f32",
        base_shape: &[2, 3],
        bytes: f32_bytes(&values),
        view_shape: vec![3, 2],
        strides: vec![4, 12],
        offset: 0,
        recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        tracked: true,
    }
}

fn expanded(values: [f32; 2]) -> Input {
    Input {
        dtype: "f32",
        base_shape: &[1, 2],
        bytes: f32_bytes(&values),
        view_shape: vec![3, 2],
        strides: vec![0, 4],
        offset: 0,
        recipe: ViewRecipe::Expand { shape: vec![3, 2] },
        tracked: true,
    }
}

fn offset_line() -> Input {
    Input {
        dtype: "f32",
        base_shape: &[6],
        bytes: f32_bytes(&[0.0, 10.0, 20.0, 30.0, 40.0, 50.0]),
        view_shape: vec![5],
        strides: vec![4],
        offset: 4,
        recipe: ViewRecipe::Slice {
            dim: 0,
            start: 1,
            end: 6,
        },
        tracked: true,
    }
}

fn wide_i64(values: &'static [i64]) -> Input {
    i64_row(&[2], values)
}

fn i64_row(shape: &'static [usize], values: &'static [i64]) -> Input {
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    Input {
        dtype: "i64",
        base_shape: shape,
        bytes,
        view_shape: shape.to_vec(),
        strides: packed_strides(shape, 8),
        offset: 0,
        recipe: ViewRecipe::Identity,
        tracked: false,
    }
}

fn bool_row(shape: &'static [usize], values: &'static [u8]) -> Input {
    Input {
        dtype: "bool",
        base_shape: shape,
        bytes: values.to_vec(),
        view_shape: shape.to_vec(),
        strides: packed_strides(shape, 1),
        offset: 0,
        recipe: ViewRecipe::Identity,
        tracked: false,
    }
}

fn spec_words(specs: &[[i64; 4]]) -> Vec<u8> {
    let mut values = vec![specs.len() as i64];
    for spec in specs {
        values.extend_from_slice(spec);
    }

    words(&values)
}

fn words(values: &[i64]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    bytes
}

fn packed_strides(shape: &[usize], width: isize) -> Vec<isize> {
    let mut strides = vec![width; shape.len()];
    let mut next = width;
    for axis in (0..shape.len()).rev() {
        strides[axis] = next;
        if axis > 0 {
            next = next.saturating_mul(shape[axis] as isize);
        }
    }

    strides
}
