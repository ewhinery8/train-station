//! Empty geometry and validation order through independent candidate and ATen workers.

use std::path::Path;

use train_station::{Dtype, ErrorKind, Layout, NormOptions, ReduceOptions, VarOptions};

use super::super::helpers::split_outcome;
use crate::contract::{AttentionWords, ConvWords};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits,
    RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationErrorKind,
    ViewRecipe,
};

const REAL_DTYPES: [&str; 4] = ["f32", "f64", "f16", "bf16"];

fn worker(role: WorkerRole, threads: u32) -> IsolatedWorker {
    let directory = std::env::var_os("TS_N4_WORKERS").expect("worker directory required");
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

fn dtype(name: &str) -> &'static Dtype {
    match name {
        "f32" => &train_station::F32_DTYPE,
        "f64" => &train_station::F64_DTYPE,
        "f16" => &train_station::F16_DTYPE,
        "bf16" => &train_station::BF16_DTYPE,
        "c64" => &train_station::C64_DTYPE,
        "c128" => &train_station::C128_DTYPE,
        "bool" => &train_station::BOOL_DTYPE,
        "i64" => &train_station::I64_DTYPE,
        _ => unreachable!("test dtype"),
    }
}

fn zero(dtype_name: &str, shape: &[usize]) -> EncodedTensor {
    let count = if shape.contains(&0) {
        0
    } else {
        shape.iter().product::<usize>()
    };

    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        vec![0; count * dtype(dtype_name).element_stride()],
    )
}

fn seed(dtype_name: &str, shape: &[usize]) -> EncodedTensor {
    let count = if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    };

    let bytes = (0..count)
        .flat_map(|index| {
            let value = (index % 3 + 1) as f32;
            match dtype_name {
                "f32" | "f16" | "bf16" => value.to_le_bytes().to_vec(),
                "f64" => f64::from(value).to_le_bytes().to_vec(),
                _ => unreachable!("real seed dtype"),
            }
        })
        .collect();

    EncodedTensor::new(shape.iter().map(|&extent| extent as u64).collect(), bytes)
}

fn fixture(operands: &[(&str, &[usize], bool)]) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, &(dtype_name, shape, tracked)) in operands.iter().enumerate() {
        let name = format!("operand{ordinal}");
        bases.push(StorageBase::typed(
            &name,
            dtype_name,
            (shape.to_vec(), zero(dtype_name, shape).bytes().to_vec()),
        ));
        let layout = Layout::from_shape(shape, dtype(dtype_name).element_stride()).unwrap();
        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: layout.byte_strides().to_vec(),
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: tracked.then(|| name.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn request(family: &str, attributes: Vec<u8>, operands: &[(&str, &[usize], bool)]) -> CaseRequest {
    CaseRequest::new(
        format!("n4-{family}-{}-{:?}", operands[0].0, operands[0].1),
        (family, "1.0.0"),
        (attributes, fixture(operands).encode().unwrap()),
    )
}

fn check(
    workers: (&mut IsolatedWorker, &mut IsolatedWorker),
    request: &CaseRequest,
    expected: (EncodedTensor, Vec<GradSlot>),
) {
    for (role, worker) in [("candidate", workers.0), ("reference", workers.1)] {
        let context = format!(
            "{role} {} attributes={:?}",
            request.case_id(),
            request.attributes()
        );
        let outcome = worker
            .execute(request)
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        let actual = split_outcome(outcome).unwrap_or_else(|error| panic!("{context}: {error:?}"));

        assert_eq!(
            actual.outputs.as_slice(),
            std::slice::from_ref(&expected.0),
            "{context}"
        );
        assert_eq!(actual.grads, expected.1, "{context}");
    }
}

fn refusal(
    workers: (&mut IsolatedWorker, &mut IsolatedWorker),
    request: &CaseRequest,
    expected: ErrorKind,
) {
    for (ordinal, worker) in [workers.0, workers.1].into_iter().enumerate() {
        let context = format!(
            "{} {} attributes={:?}",
            if ordinal == 0 {
                "candidate"
            } else {
                "reference"
            },
            request.case_id(),
            request.attributes()
        );
        let outcome = worker
            .execute(request)
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        let WorkerOutcome::Failure {
            kind,
            operation_kind,
            message,
            ..
        } = outcome
        else {
            panic!("{context} unexpectedly succeeded: {outcome:?}");
        };
        assert_eq!(kind, ValidationErrorKind::Operation, "{context}: {message}");

        if ordinal == 0 || operation_kind.is_some() {
            assert_eq!(operation_kind, Some(expected), "{context}: {message}");
        }
        if expected == ErrorKind::Execution {
            assert!(message.contains("identity"), "{context}: {message}");
        }
    }
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn reductions_skip_overflowing_domains_and_softmax_accepts_empty_rows() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for dtype_name in REAL_DTYPES {
            // ATen prod_backward allocates a comparison over the full input and
            // rejects its huge unused contiguous strides. Check exact forward
            // parity, then native VJPs on representable geometry. The core dev
            // regression separately proves exact-shape empty VJPs for all six.
            for shape in [[0, 1usize << 33, 1usize << 33], [0, 1usize << 33, 1]] {
                let gradient = shape[2] == 1;
                for keepdim in [false, true] {
                    let options = ReduceOptions::new([1isize, 2], keepdim).encode();
                    let moments = VarOptions::new([1isize, 2], keepdim, 1).encode();
                    let output = if keepdim { &[0, 1, 1][..] } else { &[0][..] };

                    for family in ["sum_dims", "product", "mean", "var", "std", "logsumexp"] {
                        // ATen logsumexp eagerly allocates exp(input), so even
                        // its forward has the same unused-stride limit.
                        if !gradient && family == "logsumexp" {
                            continue;
                        }

                        let attributes = if matches!(family, "var" | "std") {
                            moments.clone()
                        } else {
                            options.clone()
                        };

                        let mut request =
                            request(family, attributes, &[(dtype_name, &shape, gradient)]);

                        if gradient {
                            request = request
                                .with_run_kind(RunKind::Vjp)
                                .with_seed(zero(dtype_name, output));
                        }

                        let gradients = if gradient {
                            vec![GradSlot::Defined(zero(dtype_name, &shape))]
                        } else {
                            Vec::new()
                        };

                        check(
                            (&mut candidate, &mut reference),
                            &request,
                            (zero(dtype_name, output), gradients),
                        );
                        cases += 1;
                    }
                }
            }

            // ATen's safe_compute_numel rejects the exact [3e9, 7e9, 0]
            // fixture before softmax because its prefix overflows u64. The
            // core dev test owns that shape; native parity uses this boundary.
            let shape = [2_000_000_000, 3_000_000_000, 0];

            for family in ["softmax", "log_softmax"] {
                let request = request(
                    family,
                    2i64.to_le_bytes().to_vec(),
                    &[(dtype_name, &shape, true)],
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(zero(dtype_name, &shape));
                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        zero(dtype_name, &shape),
                        vec![GradSlot::Defined(zero(dtype_name, &shape))],
                    ),
                );
                cases += 1;
            }
        }
    }

    assert_eq!(cases, 192);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn norm_refuses_empty_reduced_axes_even_with_empty_outputs() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for dtype_name in ["f32", "f64", "f16", "bf16", "c64", "c128"] {
            for shape in [&[0, 0][..], &[0, 2, 0][..]] {
                for order in [f32::INFINITY, -1.0] {
                    for explicit_dtype in [false, true] {
                        let mut options = NormOptions::new(order, Some(Box::new([0])), false);
                        if explicit_dtype {
                            options = options.with_dtype(dtype(dtype_name));
                        }

                        refusal(
                            (&mut candidate, &mut reference),
                            &request("norm", options.encode(), &[(dtype_name, shape, false)]),
                            ErrorKind::Execution,
                        );
                        cases += 1;
                    }
                }
            }
        }
    }

    assert_eq!(cases, 96);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn norm_keeps_empty_outputs_with_nonempty_reduced_axes() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for dtype_name in ["f32", "f64", "f16", "bf16", "c64", "c128"] {
            let output_dtype = match dtype_name {
                "c64" => "f32",
                "c128" => "f64",
                _ => dtype_name,
            };

            for order in [f32::INFINITY, -1.0] {
                let options = NormOptions::new(order, Some(Box::new([1])), false);
                let request = request("norm", options.encode(), &[(dtype_name, &[0, 2, 0], true)])
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(zero(output_dtype, &[0, 0]));
                let output = zero(output_dtype, &[0, 0]);

                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        output,
                        vec![GradSlot::Defined(zero(dtype_name, &[0, 2, 0]))],
                    ),
                );
                cases += 1;
            }
        }
    }

    assert_eq!(cases, 24);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn padded_zero_spatial_convolution_matches_native_empty_backend() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for dtype_name in REAL_DTYPES {
            for (family, input, weight, output) in [
                ("conv1d", &[0, 3, 0][..], &[4, 3, 3][..], &[0, 4, 2][..]),
                ("conv1d", &[2, 0, 0], &[4, 0, 3], &[2, 0, 2]),
                ("conv1d", &[0, 0], &[4, 0, 3], &[0, 2]),
                ("conv2d", &[0, 3, 0, 5], &[4, 3, 3, 3], &[0, 4, 2, 7]),
                ("conv2d", &[2, 0, 5, 0], &[4, 0, 3, 3], &[2, 0, 7, 2]),
            ] {
                let operands = [
                    (dtype_name, input, true),
                    (dtype_name, weight, true),
                    (dtype_name, &[4][..], true),
                ];
                let attributes = ConvWords([1, 1, 2, 2, 1, 1, 1, 0]).encode();
                let request = request(family, attributes, &operands)
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(zero(dtype_name, output));

                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        zero(dtype_name, output),
                        vec![
                            GradSlot::Defined(zero(dtype_name, input)),
                            GradSlot::Defined(zero(dtype_name, weight)),
                            GradSlot::Defined(zero(dtype_name, &[4])),
                        ],
                    ),
                );
                cases += 1;
            }
        }
    }

    assert_eq!(cases, 40);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn attention_empty_return_precedes_grouped_head_checks() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for dtype_name in REAL_DTYPES {
            for (query, key, value, output) in [
                (
                    &[1, 3, 0, 2][..],
                    &[1, 2, 4, 2][..],
                    &[1, 2, 4, 3][..],
                    &[1, 3, 0, 3][..],
                ),
                (&[1, 3, 2, 2], &[1, 2, 4, 2], &[1, 2, 4, 0], &[1, 3, 2, 0]),
                (&[1, 3, 2, 2], &[1, 0, 4, 2], &[1, 0, 4, 3], &[1, 3, 2, 3]),
            ] {
                let request = request(
                    "scaled_dot_product_attention",
                    AttentionWords([4, 0, 0]).encode(),
                    &[
                        (dtype_name, query, true),
                        (dtype_name, key, true),
                        (dtype_name, value, true),
                    ],
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(seed(dtype_name, output));

                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        zero(dtype_name, output),
                        [query, key, value]
                            .into_iter()
                            .map(|shape| GradSlot::Defined(zero(dtype_name, shape)))
                            .collect(),
                    ),
                );
                cases += 1;
            }
        }
    }

    assert_eq!(cases, 24);
}

#[test]
#[ignore = "requires source-matched independent workers and pinned native shim"]
fn empty_gather_and_index_select_preserve_distinct_validation_orders() {
    let mut cases = 0;

    for threads in [1, 4] {
        let mut candidate = worker(WorkerRole::Candidate, threads);
        let mut reference = worker(WorkerRole::Reference, threads);
        for index_dtype in ["f32", "f64", "bool"] {
            for index_shape in [&[2, 0][..], &[0][..], &[0, 7, 3][..]] {
                let valid_rank = index_shape.len() == 2;
                let mut request = request(
                    "gather",
                    1i64.to_le_bytes().to_vec(),
                    &[
                        ("f32", &[2, 3], valid_rank),
                        (index_dtype, index_shape, false),
                    ],
                );

                if valid_rank {
                    request = request
                        .with_run_kind(RunKind::Vjp)
                        .with_seed(zero("f32", index_shape));
                }

                check(
                    (&mut candidate, &mut reference),
                    &request,
                    (
                        zero("f32", index_shape),
                        if valid_rank {
                            vec![GradSlot::Defined(zero("f32", &[2, 3])), GradSlot::Unused]
                        } else {
                            vec![]
                        },
                    ),
                );
                cases += 1;
            }

            for (source, index, dim, expected) in [
                (&[2, 3][..], &[0][..], 1i64, ErrorKind::Dtype),
                (&[2, 3][..], &[0, 2][..], 1, ErrorKind::Index),
                (&[][..], &[0][..], 0, ErrorKind::Shape),
                (&[2, 3][..], &[0][..], 2, ErrorKind::Index),
            ] {
                refusal(
                    (&mut candidate, &mut reference),
                    &request(
                        "index_select",
                        dim.to_le_bytes().to_vec(),
                        &[("f32", source, false), (index_dtype, index, false)],
                    ),
                    expected,
                );
                cases += 1;
            }
        }
    }

    assert_eq!(cases, 42);
}
