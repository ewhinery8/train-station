//! Shared-leaf and graph-recipe probes against the LibTorch reference worker.

use std::path::PathBuf;

use train_station_validation::worker::{
    EncodedTensor, GradSlot, IsolatedWorker, RunKind, WorkerOutcome, WorkerRole, WorkerSettings,
};
use train_station_validation::{
    CaseRequest, Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

#[path = "../common/mod.rs"]
mod common;
mod lifecycle;

use common::f32_bytes;

#[test]
fn shared_leaf_and_graph_recipes_match_libtorch() {
    let mut candidate = worker(WorkerRole::Candidate);
    let mut reference = worker(WorkerRole::Reference);

    assert_eq!(
        run(&mut candidate, transpose_request(true)),
        run(&mut reference, transpose_request(true)),
        "x + x.t() storage gradient"
    );

    for (name, words, vjp) in [
        ("no_grad", vec![1u32], true),
        ("detach", vec![2], true),
        ("retain", vec![3, 1], false),
        ("consumed", vec![3, 0], false),
        ("absent", vec![4], true),
        ("rebind", vec![5, 1], false),
        ("snapshot", vec![5, 0], false),
    ] {
        let got = run(&mut candidate, probe_request(name, &words, vjp));
        let expect = run(&mut reference, probe_request(name, &words, vjp));
        assert_eq!(got, expect, "{name}");
    }

    for (name, request) in leaf_cases() {
        let got = run(&mut candidate, request.clone());
        let expect = run(&mut reference, request);
        assert_eq!(got, expect, "{name}");
    }

    let _ = candidate.shutdown();
    let _ = reference.shutdown();
}

fn transpose_request(vjp: bool) -> CaseRequest {
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let identity = TensorIdentity {
        base_id: "shared".to_string(),
        leaf_id: Some("leaf-shared".to_string()),
        view_recipe: ViewRecipe::Identity,
    };
    let left = FixtureTensor::new(
        "left",
        TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![8, 4],
            byte_offset: 0,
        },
        identity,
    );
    let right = FixtureTensor::new(
        "transposed",
        TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![4, 8],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "shared".to_string(),
            leaf_id: Some("leaf-shared".to_string()),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );

    let fixture = Fixture::new(
        vec![StorageBase::new("shared", vec![2, 2], bytes)],
        vec![left, right],
    );

    let mut request = CaseRequest::new(
        "transpose-leaf",
        ("add", "1.0.0"),
        (Vec::new(), fixture.encode().unwrap()),
    );

    if vjp {
        let mut seed = Vec::new();
        for value in [1.0f32, 2.0, 0.0, 4.0] {
            seed.extend_from_slice(&value.to_le_bytes());
        }

        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(vec![2, 2], seed));
    }

    request
}

fn probe_request(name: &str, words: &[u32], vjp: bool) -> CaseRequest {
    let (inputs, shape) = if words[0] == 1 || words[0] == 4 {
        (2, vec![2usize])
    } else {
        (1, vec![2usize])
    };

    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for index in 0..inputs {
        let id = if index == 0 { "left" } else { "right" };
        let values = if index == 0 {
            [1.0f32, -2.0]
        } else {
            [0.5, 3.0]
        };

        let mut bytes = Vec::new();
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        bases.push(StorageBase::new(id, shape.clone(), bytes));
        tensors.push(FixtureTensor::new(
            id,
            TensorLayout {
                shape: shape.clone(),
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.to_string(),
                leaf_id: vjp.then(|| format!("leaf-{id}")),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    let mut attributes = Vec::new();
    for word in words {
        attributes.extend_from_slice(&word.to_le_bytes());
    }

    let fixture = Fixture::new(bases, tensors);
    let mut request = CaseRequest::new(
        name,
        ("graph_probe", "1.0.0"),
        (attributes, fixture.encode().unwrap()),
    );

    if vjp {
        let mut seed = Vec::new();
        for value in [1.0f32, 1.0] {
            seed.extend_from_slice(&value.to_le_bytes());
        }

        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(vec![2], seed));
    }
    request
}

fn encode_defined(tensor: EncodedTensor) -> Vec<u8> {
    let mut row = Vec::new();
    row.extend_from_slice(&(tensor.shape().len() as u64).to_le_bytes());

    for dim in tensor.shape() {
        row.extend_from_slice(&dim.to_le_bytes());
    }

    row.extend_from_slice(tensor.bytes());
    row
}

fn leaf_cases() -> Vec<(&'static str, CaseRequest)> {
    let empty = |name: &str, shape: Vec<usize>, strides: Vec<isize>| {
        tracked(
            name,
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            (Vec::new(), ViewRecipe::Identity),
        )
    };

    vec![
        (
            "empty-2x0",
            binary_vjp(
                ("add", "empty-row"),
                &[
                    empty("left", vec![2, 0], vec![0, 4]),
                    empty("right", vec![2, 0], vec![0, 4]),
                ],
                vec![2, 0],
            ),
        ),
        (
            "empty-batch",
            binary_vjp(
                ("matmul", "empty-batch"),
                &[
                    empty("left", vec![0, 2, 3], vec![24, 12, 4]),
                    empty("right", vec![0, 3, 4], vec![48, 16, 4]),
                ],
                vec![0, 2, 4],
            ),
        ),
        (
            "transpose-only",
            unary_vjp(
                ("square", "transpose-only"),
                tracked(
                    "base",
                    TensorLayout {
                        shape: vec![3, 2],
                        byte_strides: vec![4, 12],
                        byte_offset: 0,
                    },
                    (
                        f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                        ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                    ),
                ),
                vec![3, 2],
            ),
        ),
        (
            "slice-only",
            unary_vjp(
                ("square", "slice-only"),
                tracked(
                    "base",
                    TensorLayout {
                        shape: vec![2],
                        byte_strides: vec![4],
                        byte_offset: 4,
                    },
                    (
                        f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
                        ViewRecipe::Slice {
                            dim: 0,
                            start: 1,
                            end: 3,
                        },
                    ),
                ),
                vec![2],
            ),
        ),
        (
            "slice-plus-vector",
            binary_vjp(
                ("add", "slice-plus-vector"),
                &[
                    tracked(
                        "wide",
                        TensorLayout {
                            shape: vec![2],
                            byte_strides: vec![4],
                            byte_offset: 4,
                        },
                        (
                            f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
                            ViewRecipe::Slice {
                                dim: 0,
                                start: 1,
                                end: 3,
                            },
                        ),
                    ),
                    tracked(
                        "narrow",
                        TensorLayout {
                            shape: vec![2],
                            byte_strides: vec![4],
                            byte_offset: 0,
                        },
                        (f32_bytes(&[10.0, 20.0]), ViewRecipe::Identity),
                    ),
                ],
                vec![2],
            ),
        ),
    ]
}

fn tracked(
    id: &str,
    layout: TensorLayout,
    body: (Vec<u8>, ViewRecipe),
) -> (StorageBase, FixtureTensor) {
    let (bytes, recipe) = body;
    let base_shape = match &recipe {
        ViewRecipe::Identity => layout.shape.clone(),
        ViewRecipe::Transpose { .. } => vec![2, 3],
        ViewRecipe::Slice { .. } => vec![4],
        _ => layout.shape.clone(),
    };
    let base = StorageBase::new(id, base_shape, bytes);
    let tensor = FixtureTensor::new(
        id,
        layout,
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: recipe,
        },
    );

    (base, tensor)
}

fn unary_vjp(
    names: (&str, &str),
    input: (StorageBase, FixtureTensor),
    seed_shape: Vec<usize>,
) -> CaseRequest {
    let (operation, name) = names;
    let (base, tensor) = input;
    let fixture = Fixture::new(vec![base], vec![tensor]);
    let seed_len = seed_shape.iter().product::<usize>();

    vjp_request(
        (name, operation),
        fixture,
        (seed_shape, vec![1.0; seed_len]),
    )
}

fn binary_vjp(
    names: (&str, &str),
    inputs: &[(StorageBase, FixtureTensor)],
    seed_shape: Vec<usize>,
) -> CaseRequest {
    let (operation, name) = names;

    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (base, tensor) in inputs {
        bases.push(base.clone());
        tensors.push(tensor.clone());
    }

    let seed_len = seed_shape.iter().product::<usize>();

    vjp_request(
        (name, operation),
        Fixture::new(bases, tensors),
        (seed_shape, vec![1.0; seed_len]),
    )
}

fn vjp_request(names: (&str, &str), fixture: Fixture, seed: (Vec<usize>, Vec<f32>)) -> CaseRequest {
    let (name, operation) = names;
    let (seed_shape, seed) = seed;

    CaseRequest::new(
        name,
        (operation, "1.0.0"),
        (Vec::new(), fixture.encode().unwrap()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(
        seed_shape.into_iter().map(|dim| dim as u64).collect(),
        f32_bytes(&seed),
    ))
}

fn run(worker: &mut IsolatedWorker, request: CaseRequest) -> Vec<Vec<u8>> {
    let name = request.case_id().to_string();
    let outcome = worker
        .execute(&request)
        .unwrap_or_else(|error| panic!("{name} {error}"));
    outcome_rows(&name, outcome)
}

fn outcome_rows(name: &str, outcome: WorkerOutcome) -> Vec<Vec<u8>> {
    match outcome {
        WorkerOutcome::Checked { outputs, grads, .. } => {
            let mut rows: Vec<Vec<u8>> = outputs.into_iter().map(encode_defined).collect();

            for slot in grads {
                rows.push(match slot {
                    GradSlot::Defined(tensor) => encode_defined(tensor),
                    GradSlot::Unused => b"absent".to_vec(),
                });
            }

            rows
        }
        WorkerOutcome::Outputs(outputs) => outputs.into_iter().map(encode_defined).collect(),
        WorkerOutcome::Failure { message, .. } => panic!("{name} {message}"),
        WorkerOutcome::Timed { .. } => panic!("{name} timed"),
        WorkerOutcome::Completed { .. } => panic!("{name} unexpected lifecycle proof"),
    }
}

fn worker(role: WorkerRole) -> IsolatedWorker {
    let path = if role == WorkerRole::Candidate {
        std::env::var_os("TS98_CANDIDATE_WORKER")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_train-station-candidate")))
    } else {
        std::env::var_os("TS98_REFERENCE_WORKER")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_train-station-reference")))
    };

    common::worker(&path, role, WorkerSettings::DEFAULT)
}

#[test]
fn leaf_gradient_lifecycle_matches_native_preservation() {
    let values = [[1.0f32, -2.0], [0.5, -1.5], [-2.0, 0.25]];
    let inputs: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(index, values)| {
            tracked(
                &format!("input-{index}"),
                TensorLayout {
                    shape: vec![2],
                    byte_strides: vec![4],
                    byte_offset: 0,
                },
                (f32_bytes(values), ViewRecipe::Identity),
            )
        })
        .collect();

    let fixture = Fixture::new(
        inputs.iter().map(|(base, _)| base.clone()).collect(),
        inputs.into_iter().map(|(_, tensor)| tensor).collect(),
    );

    let request = CaseRequest::new(
        "leaf-gradient-lifecycle",
        ("graph_probe", "1.0.0"),
        (21u32.to_le_bytes().to_vec(), fixture.encode().unwrap()),
    );

    for role in [WorkerRole::Candidate, WorkerRole::Reference] {
        let mut worker = worker(role);
        let rows = run(&mut worker, request.clone());
        let expected = lifecycle_expectation();
        assert_eq!(rows, expected, "{role:?}: signed seeded lifecycle");

        // The same strict gate must reject clearing, replacement of accumulation,
        // loss of a present zero, and invention of a gradient after either reset.
        for (offset, replacement) in [
            (6, [0.0, 0.0, 0.0]),
            (9, [1.0, -8.0, -0.5]),
            (15, [0.0, 0.0, 0.0]),
            (0, [1.0, 0.0, 0.0]),
            (12, [1.0, 0.0, 0.0]),
            (18, [1.0, 0.0, 0.0]),
        ] {
            let mut fault = rows.clone();
            let start = 16 + offset * 4;
            fault[0][start..start + 12].copy_from_slice(&f32_bytes(&replacement));
            assert_ne!(fault, expected, "{role:?} state fault at {offset} escaped");
        }

        worker.shutdown().unwrap();
    }
}

fn lifecycle_expectation() -> Vec<Vec<u8>> {
    // x=[1,-2], s=[1/2,-3/2]: 2*x*s=[1,6]. After x+=1,
    // t=[-2,1/4] contributes [-8,-1/2]; native accumulation gives [-7,11/2].
    let mut values = vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 6.0];
    values.extend([1.0, 1.0, 6.0, 1.0, -7.0, 5.5]);
    values.extend([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, -1.0]);

    vec![encode_defined(EncodedTensor::new(
        vec![23],
        f32_bytes(&values),
    ))]
}
