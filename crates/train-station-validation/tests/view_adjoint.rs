//! Expand, slice and signed-start narrow VJPs against the LibTorch reference worker.

use train_station_validation::worker::{
    EncodedTensor, GradSlot, IsolatedWorker, RunKind, WorkerOutcome, WorkerRole, WorkerSettings,
};
use train_station_validation::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

mod common;

use common::{candidate_bin, f32_bytes, reference_bin, worker};

#[test]
fn expand_slice_and_broadcast_vjps_match_libtorch() {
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

    for probe in cases() {
        let got = grads(&mut candidate, probe);
        let expect = grads(&mut reference, probe);
        assert_eq!(got, expect, "{}", probe.name);
    }

    for case in broadcast_cases() {
        let got = add_grad(&mut candidate, &case);
        let expect = add_grad(&mut reference, &case);
        assert_eq!(got, expect, "{}", case.name);
    }

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

fn cases() -> Vec<Probe<'static>> {
    vec![
        Probe {
            name: "narrow-negative-start",
            words: &[4, u32::MAX, (-3i32) as u32, 2],
            shape: &[2, 4],
            values: &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            seed_shape: &[2, 2],
            seed: &[0.25, -0.5, 0.75, -1.0],
        },
        Probe {
            name: "expand-overlap",
            words: &[1, 2, 3, 4],
            shape: &[1, 4],
            values: &[1.0, 2.0, 3.0, 4.0],
            seed_shape: &[3, 4],
            seed: &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        },
        Probe {
            name: "slice",
            words: &[2, 0, 1, 3],
            shape: &[4, 4],
            values: &[
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ],
            seed_shape: &[2, 4],
            seed: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        },
        Probe {
            name: "slice-transpose",
            words: &[3, 0, 1, 3, 0, 1],
            shape: &[4, 4],
            values: &[
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ],
            seed_shape: &[4, 2],
            seed: &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        },
        Probe {
            name: "rank9-expand",
            words: &[1, 9, 2, 1, 1, 1, 1, 1, 1, 1, 3],
            shape: &[1],
            values: &[2.0],
            seed_shape: &[2, 1, 1, 1, 1, 1, 1, 1, 3],
            seed: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
    ]
}

#[derive(Clone, Copy)]
struct Probe<'a> {
    name: &'a str,
    words: &'a [u32],
    shape: &'a [usize],
    values: &'a [f32],
    seed_shape: &'a [usize],
    seed: &'a [f32],
}

fn grads(worker: &mut IsolatedWorker, probe: Probe<'_>) -> Vec<u8> {
    let request = request(probe);
    let name = probe.name;

    match worker.execute(&request).expect(name) {
        WorkerOutcome::Checked { grads, .. } => match grads.first() {
            Some(GradSlot::Defined(tensor)) => tensor.bytes().to_vec(),
            other => panic!("{name} grad {other:?}"),
        },
        other => panic!("{name} outcome {other:?}"),
    }
}

fn request(probe: Probe<'_>) -> train_station_validation::CaseRequest {
    let Probe {
        name,
        words,
        shape,
        values,
        seed_shape,
        seed,
    } = probe;

    let mut attributes = Vec::new();
    for word in words {
        attributes.extend_from_slice(&word.to_le_bytes());
    }

    let strides = packed_strides(shape);
    let fixture = Fixture::new(
        vec![StorageBase::new("input", shape.to_vec(), f32_bytes(values))],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".to_string(),
                leaf_id: Some("leaf-input".to_string()),
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    train_station_validation::CaseRequest::new(
        name,
        ("view_probe", "1.0.0"),
        (attributes, fixture.encode().expect("fixture")),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(
        seed_shape.iter().map(|dim| *dim as u64).collect(),
        f32_bytes(seed),
    ))
}

fn packed_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![4isize; shape.len()];
    let mut acc = 4isize;

    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= shape[axis] as isize;
    }

    strides
}

struct AddCase {
    name: &'static str,
    left: (&'static [usize], &'static [f32]),
    right: (&'static [usize], &'static [f32]),
    seed: (&'static [usize], &'static [f32]),
    offset: usize,
}

fn broadcast_cases() -> Vec<AddCase> {
    vec![
        AddCase {
            name: "scalar-to-tensor",
            left: (&[], &[3.0]),
            right: (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            seed: (&[2, 3], &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            offset: 0,
        },
        AddCase {
            name: "multiple-axes",
            left: (&[2, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            right: (&[3], &[0.5, 0.25, 0.125]),
            seed: (&[2, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            offset: 0,
        },
        AddCase {
            name: "zero-with-one",
            left: (&[2, 0, 3], &[]),
            right: (&[1, 3], &[1.0, 2.0, 3.0]),
            seed: (&[2, 0, 3], &[]),
            offset: 0,
        },
        AddCase {
            name: "rank9",
            left: (
                &[2, 1, 1, 1, 1, 1, 1, 1, 3],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            right: (&[3], &[1.0, 1.0, 1.0]),
            seed: (
                &[2, 1, 1, 1, 1, 1, 1, 1, 3],
                &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ),
            offset: 0,
        },
        AddCase {
            name: "offset-cotangent-parent",
            left: (&[4], &[9.0, 1.0, 2.0, 3.0, 4.0]),
            right: (
                &[3, 4],
                &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ),
            seed: (
                &[3, 4],
                &[
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                ],
            ),
            offset: 4,
        },
    ]
}

fn add_grad(worker: &mut IsolatedWorker, case: &AddCase) -> Vec<Vec<u8>> {
    let request = add_request(case);
    match worker.execute(&request).expect(case.name) {
        WorkerOutcome::Checked { grads, .. } => grads
            .into_iter()
            .map(|slot| match slot {
                GradSlot::Defined(tensor) => tensor.bytes().to_vec(),
                GradSlot::Unused => Vec::new(),
            })
            .collect(),
        other => panic!("{} outcome {other:?}", case.name),
    }
}

fn add_request(case: &AddCase) -> train_station_validation::CaseRequest {
    let left_bytes = f32_bytes(case.left.1);
    let right_bytes = f32_bytes(case.right.1);

    let (left_base, left_tensor) = if case.offset == 0 {
        (
            case.left.0.to_vec(),
            tensor(TensorParts {
                name: "left",
                shape: case.left.0,
                offset: 0,
                recipe: ViewRecipe::Identity,
            }),
        )
    } else {
        (
            vec![case.left.1.len()],
            tensor(TensorParts {
                name: "left",
                shape: case.left.0,
                offset: case.offset,
                recipe: ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: case.left.1.len(),
                },
            }),
        )
    };

    let fixture = Fixture::new(
        vec![
            StorageBase::new("left", left_base, left_bytes),
            StorageBase::new("right", case.right.0.to_vec(), right_bytes),
        ],
        vec![
            left_tensor,
            tensor(TensorParts {
                name: "right",
                shape: case.right.0,
                offset: 0,
                recipe: ViewRecipe::Identity,
            }),
        ],
    );

    train_station_validation::CaseRequest::new(
        case.name,
        ("add", "1.0.0"),
        (Vec::new(), fixture.encode().expect("fixture")),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(
        case.seed.0.iter().map(|dim| *dim as u64).collect(),
        f32_bytes(case.seed.1),
    ))
}

struct TensorParts<'a> {
    name: &'a str,
    shape: &'a [usize],
    offset: usize,
    recipe: ViewRecipe,
}

fn tensor(parts: TensorParts<'_>) -> FixtureTensor {
    let TensorParts {
        name,
        shape,
        offset,
        recipe,
    } = parts;
    FixtureTensor::new(
        name,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: packed_strides(shape),
            byte_offset: offset,
        },
        TensorIdentity {
            base_id: name.to_string(),
            leaf_id: Some(format!("leaf-{name}")),
            view_recipe: recipe,
        },
    )
}
