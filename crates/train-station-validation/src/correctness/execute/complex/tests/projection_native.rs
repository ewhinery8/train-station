//! Exact shape and complex projection regressions through independent candidate and native workers.

use std::path::Path;

use train_station::{BackwardOptions, Bool, Layout, Tensor};

use crate::correctness::execute::helpers::split_outcome;
use crate::correctness::seed_graphs::packed;
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits,
    RunKind, WorkerConfiguration, WorkerRole, WorkerSettings,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

type Operand<'a> = (&'a [usize], &'a [(f64, f64)]);

fn worker(role: WorkerRole, threads: u32) -> IsolatedWorker {
    let directory = std::env::var_os("TS_PROJECTION_WORKERS").expect("worker directory required");
    let binary = match role {
        WorkerRole::Candidate => "train-station-candidate",
        WorkerRole::Reference => "train-station-reference",
    };
    let settings = WorkerSettings::new(threads, MathMode::Strict, ProtocolLimits::DEFAULT)
        .with_timeout_milliseconds(120_000);
    let configuration = WorkerConfiguration::new(role, BackendKind::Cpu, settings).unwrap();
    let mut worker =
        IsolatedWorker::spawn(&Path::new(&directory).join(binary), configuration).unwrap();
    worker.handshake(role).unwrap();

    worker
}

fn encoded(narrow: bool, shape: &[usize], values: &[(f64, f64)]) -> EncodedTensor {
    let bytes = values
        .iter()
        .flat_map(|&(real, imaginary)| {
            if narrow {
                [real as f32, imaginary as f32]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
            } else {
                [real, imaginary]
                    .into_iter()
                    .flat_map(f64::to_le_bytes)
                    .collect()
            }
        })
        .collect();

    EncodedTensor::new(shape.iter().map(|&extent| extent as u64).collect(), bytes)
}

fn fixture(narrow: bool, operands: &[Operand<'_>], mask: u32) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (ordinal, &(shape, values)) in operands.iter().enumerate() {
        let id = format!("operand{ordinal}");
        bases.push(StorageBase::typed(
            &id,
            if narrow { "c64" } else { "c128" },
            (
                shape.to_vec(),
                encoded(narrow, shape, values).bytes().to_vec(),
            ),
        ));
        let layout = Layout::from_shape(shape, if narrow { 8 } else { 16 }).unwrap();
        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: layout.byte_strides().to_vec(),
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: (mask & (1 << ordinal) != 0).then(|| id.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn check(
    workers: (&mut IsolatedWorker, &mut IsolatedWorker),
    request: &CaseRequest,
    expected: (EncodedTensor, Vec<GradSlot>),
) {
    for worker in [workers.0, workers.1] {
        let actual = split_outcome(worker.execute(request).unwrap()).unwrap();
        assert_eq!(actual.outputs.as_slice(), std::slice::from_ref(&expected.0));
        assert_eq!(actual.grads, expected.1);
    }
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn empty_complex_linear_native_values_zero_signs_and_seeded_vjps() {
    let mut observations = 0;
    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for narrow in [true, false] {
            for shape in [&[2, 0][..], &[2, 2, 0][..], &[0][..]] {
                for bias_kind in 0..3 {
                    let output_shape = match shape.len() {
                        1 => &[3][..],
                        2 => &[2, 3][..],
                        _ => &[2, 2, 3][..],
                    };
                    let count = output_shape.iter().product::<usize>();

                    let bias = match bias_kind {
                        1 => &[(-0.0, -0.0)][..],
                        _ => &[(-0.0, 0.0), (-2.0, 3.0), (0.0, -0.0)][..],
                    };
                    let bias_shape = if bias_kind == 1 { &[][..] } else { &[3][..] };

                    let mut operands = vec![(shape, &[][..]), (&[3, 0][..], &[][..])];
                    if bias_kind != 0 {
                        operands.push((bias_shape, bias));
                    }

                    let fixture = fixture(narrow, &operands, 7);

                    let values: Vec<_> = (0..count)
                        .map(|index| match bias_kind {
                            0 => (0.0, 0.0),
                            1 if shape.len() != 2 => (0.0, 0.0),
                            1 => (0.0, -0.0),
                            _ => {
                                let (real, imaginary) = bias[index % 3];
                                (real, imaginary + real * 0.0)
                            }
                        })
                        .collect();
                    let seed: Vec<_> = (0..count)
                        .map(|index| (index as f64 + 1.0, 1.0 - index as f64))
                        .collect();

                    let mut gradients = vec![
                        GradSlot::Defined(encoded(narrow, shape, &[])),
                        GradSlot::Defined(encoded(narrow, &[3, 0], &[])),
                    ];

                    if bias_kind != 0 {
                        let mut bias_gradient = vec![(0.0, 0.0); bias.len()];
                        for (index, &(real, imaginary)) in seed.iter().enumerate() {
                            let lane = index % bias.len();
                            bias_gradient[lane].0 += real;
                            bias_gradient[lane].1 += imaginary;
                        }
                        gradients.push(GradSlot::Defined(encoded(
                            narrow,
                            bias_shape,
                            &bias_gradient,
                        )));
                    }

                    let request = CaseRequest::new(
                        "complex-linear-empty",
                        ("linear", "1.0.0"),
                        (vec![], fixture.encode().unwrap()),
                    )
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(encoded(narrow, output_shape, &seed));

                    check(
                        (&mut candidate, &mut reference),
                        &request,
                        (encoded(narrow, output_shape, &values), gradients),
                    );
                    observations += 1;
                }
            }
        }
    }

    assert_eq!(observations, 36);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn complex_linear_and_bmm_native_requested_vjps_match_exact_coordinate_polynomials() {
    let mut observations = 0;
    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for narrow in [true, false] {
            for family in ["linear", "bmm"] {
                let left = [(1.0, 2.0), (3.0, -1.0), (-2.0, 1.0), (1.0, 1.0)];
                let right = [(2.0, -1.0), (-1.0, 2.0), (1.0, 1.0), (2.0, 0.0)];
                let bias = [(1.0, -1.0), (-2.0, 1.0)];

                let (left_shape, right_shape, output_shape) = if family == "linear" {
                    (&[2, 2][..], &[2, 2][..], &[2, 2][..])
                } else {
                    (&[2, 1, 2][..], &[2, 2, 1][..], &[2, 1, 1][..])
                };
                let masks = if family == "linear" {
                    &[1, 2, 4, 7][..]
                } else {
                    &[1, 2, 3][..]
                };

                for &mask in masks {
                    let mut operands = vec![(left_shape, &left[..]), (right_shape, &right[..])];
                    if family == "linear" {
                        operands.push((&[2], &bias));
                    }

                    let fixture = fixture(narrow, &operands, mask);

                    // These small integer polynomials are exact in both component widths.
                    let (output, seed, derivatives) = if family == "linear" {
                        (
                            vec![(4.0, 9.0), (3.0, 2.0), (-5.0, 4.0), (-3.0, 2.0)],
                            vec![(1.0, 1.0), (2.0, -1.0), (-1.0, 2.0), (1.0, 0.0)],
                            vec![
                                vec![(2.0, 0.0), (5.0, -5.0), (-3.0, 2.0), (7.0, 0.0)],
                                vec![(7.0, -4.0), (3.0, 7.0), (-2.0, -6.0), (8.0, -2.0)],
                                vec![(0.0, 3.0), (3.0, -1.0)],
                            ],
                        )
                    } else {
                        (
                            vec![(3.0, 10.0), (-1.0, 1.0)],
                            vec![(1.0, 1.0), (-1.0, 2.0)],
                            vec![
                                vec![(1.0, 3.0), (1.0, -3.0), (1.0, 3.0), (-2.0, 4.0)],
                                vec![(3.0, -1.0), (2.0, 4.0), (4.0, -3.0), (1.0, 3.0)],
                            ],
                        )
                    };

                    let gradients = derivatives
                        .iter()
                        .enumerate()
                        .map(|(ordinal, values)| {
                            if mask & (1 << ordinal) == 0 {
                                GradSlot::Unused
                            } else {
                                GradSlot::Defined(encoded(narrow, operands[ordinal].0, values))
                            }
                        })
                        .collect();

                    let request = CaseRequest::new(
                        "complex-projection-seeded",
                        (family, "1.0.0"),
                        (vec![], fixture.encode().unwrap()),
                    )
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(encoded(narrow, output_shape, &seed));

                    check(
                        (&mut candidate, &mut reference),
                        &request,
                        (encoded(narrow, output_shape, &output), gradients),
                    );
                    observations += 1;
                }
            }
        }
    }

    assert_eq!(observations, 28);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn linear_broadcast_bias_native_values_and_seeded_vjps() {
    let mut observations = 0;
    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for narrow in [true, false] {
            for input_shape in [&[2, 2][..], &[2, 1, 2][..]] {
                let output_shape = input_shape;
                let left = [(1.0, 2.0), (3.0, -1.0), (-2.0, 1.0), (1.0, 1.0)];
                let right = [(2.0, -1.0), (-1.0, 2.0), (1.0, 1.0), (2.0, 0.0)];
                let bias = [(1.0, -1.0), (-2.0, 1.0)];

                let fixture = fixture(
                    narrow,
                    &[(input_shape, &left), (&[2, 2], &right), (&[2, 1], &bias)],
                    7,
                );
                let seed = [(1.0, 1.0), (2.0, -1.0), (-1.0, 2.0), (1.0, 0.0)];

                let request = CaseRequest::new(
                    "linear-broadcast-bias",
                    ("linear", "1.0.0"),
                    (vec![], fixture.encode().unwrap()),
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(encoded(narrow, output_shape, &seed));

                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        encoded(
                            narrow,
                            output_shape,
                            &[(4.0, 9.0), (6.0, 0.0), (-8.0, 6.0), (-3.0, 2.0)],
                        ),
                        vec![
                            GradSlot::Defined(encoded(
                                narrow,
                                input_shape,
                                &[(2.0, 0.0), (5.0, -5.0), (-3.0, 2.0), (7.0, 0.0)],
                            )),
                            GradSlot::Defined(encoded(
                                narrow,
                                &[2, 2],
                                &[(7.0, -4.0), (3.0, 7.0), (-2.0, -6.0), (8.0, -2.0)],
                            )),
                            GradSlot::Defined(encoded(narrow, &[2, 1], &[(3.0, 0.0), (0.0, 2.0)])),
                        ],
                    ),
                );

                observations += 1;
            }
        }
    }

    assert_eq!(observations, 8);
}

fn real_encoded(shape: &[usize], values: &[f32]) -> EncodedTensor {
    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn real_linear_broadcast_bias_native_values_and_seeded_vjps() {
    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for (input_shape, output_shape) in [(&[2, 2][..], &[2, 3][..]), (&[2, 1, 2], &[2, 1, 3])] {
            let operands = [
                ("input", input_shape, &[1.0, 2.0, 3.0, 4.0][..]),
                ("weight", &[3, 2][..], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0][..]),
                ("bias", &[2, 1][..], &[10.0, 20.0][..]),
            ];

            let (bases, tensors) = operands
                .into_iter()
                .map(|(name, shape, values)| {
                    packed(name, (shape, values), (true, ViewRecipe::Identity)).unwrap()
                })
                .unzip();

            let request = CaseRequest::new(
                "real-linear-broadcast-bias",
                ("linear", "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(real_encoded(output_shape, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));

            check(
                (&mut candidate, &mut reference),
                &request,
                (
                    real_encoded(output_shape, &[11.0, 12.0, 13.0, 23.0, 24.0, 27.0]),
                    vec![
                        GradSlot::Defined(real_encoded(input_shape, &[4.0, 5.0, 10.0, 11.0])),
                        GradSlot::Defined(real_encoded(
                            &[3, 2],
                            &[13.0, 18.0, 17.0, 24.0, 21.0, 30.0],
                        )),
                        GradSlot::Defined(real_encoded(&[2, 1], &[6.0, 15.0])),
                    ],
                ),
            );
        }
    }
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn functional_masked_fill_matches_native_expansion_and_seeded_reduction() {
    let input = Tensor::from_iter([1.0f32, 2.0, 3.0], &[1, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mask = Tensor::from_iter([true, false].map(Bool::from_bool), &[2, 1]).unwrap();
    let output = input.masked_fill(&mask, -1.0).unwrap();
    let seed = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    output
        .backward_with(
            (BackwardOptions::default()).with_seed(Tensor::from_iter(seed, &[2, 3]).unwrap()),
        )
        .unwrap();

    let expected_output = real_encoded(&[2, 3], &[-1.0, -1.0, -1.0, 1.0, 2.0, 3.0]);
    let expected_gradient = real_encoded(&[1, 3], &[4.0, 5.0, 6.0]);

    assert_eq!(
        real_encoded(output.shape(), &output.to_vec::<f32>().unwrap()),
        expected_output
    );
    assert_eq!(
        real_encoded(
            input.shape(),
            &input.grad().unwrap().to_vec::<f32>().unwrap()
        ),
        expected_gradient
    );

    // The existing native recipe clones then fills. Expanding the leaf as a view
    // first is exactly the functional broadcast, including reduction to the base leaf.
    let fixture = Fixture::new(
        vec![
            StorageBase::typed(
                "input",
                "f32",
                (
                    vec![1, 3],
                    real_encoded(&[1, 3], &[1.0, 2.0, 3.0]).bytes().to_vec(),
                ),
            ),
            StorageBase::typed("mask", "bool", (vec![2, 1], vec![1, 0])),
        ],
        vec![
            FixtureTensor::new(
                "input",
                TensorLayout {
                    shape: vec![2, 3],
                    byte_strides: vec![0, 4],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "input".into(),
                    leaf_id: Some("input".into()),
                    view_recipe: ViewRecipe::Expand { shape: vec![2, 3] },
                },
            ),
            FixtureTensor::new(
                "mask",
                TensorLayout {
                    shape: vec![2, 1],
                    byte_strides: vec![1, 1],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "mask".into(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            ),
        ],
    );

    let request = CaseRequest::new(
        "functional-masked-fill-expanded",
        ("masked_fill", "1.0.0"),
        ((-1.0f32).to_le_bytes().to_vec(), fixture.encode().unwrap()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(real_encoded(&[2, 3], &seed));

    for threads in [1, 4] {
        check(
            (
                &mut worker(WorkerRole::Candidate, threads),
                &mut worker(WorkerRole::Reference, threads),
            ),
            &request,
            (
                expected_output.clone(),
                vec![
                    GradSlot::Defined(expected_gradient.clone()),
                    GradSlot::Unused,
                ],
            ),
        );
    }
}
