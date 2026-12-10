//! Literal F32 transport and unsupported-domain timing gates.
use super::super::{materialize, operands_from};
use crate::worker::{CandidateRegistry, CaseRequest, TimingPattern, TimingScope, TimingTicket};

pub(in crate::worker) fn literal_test_request() -> (CaseRequest, TimingTicket, [Vec<u32>; 2]) {
    let expected = [
        vec![0x80000000, 0x7f812345, 0x7fc54321, 0x3fa00000],
        vec![0, 0xff812345, 0xffc54321, 0xc0000000],
    ];

    let bases = expected
        .iter()
        .enumerate()
        .map(|(index, bits)| {
            crate::StorageBase::new(
                format!("literal{index}"),
                vec![2, 2],
                bits.iter()
                    .flat_map(|bits| u32::to_le_bytes(*bits))
                    .collect(),
            )
        })
        .collect();

    let tensors = (0..2)
        .map(|index| {
            let id = format!("literal{index}");
            crate::FixtureTensor::new(
                id.clone(),
                crate::TensorLayout {
                    shape: vec![2, 2],
                    byte_strides: vec![8, 4],
                    byte_offset: 0,
                },
                crate::TensorIdentity {
                    base_id: id.clone(),
                    leaf_id: Some(id),
                    view_recipe: crate::ViewRecipe::Identity,
                },
            )
        })
        .collect();

    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
        .with_shape((2, [2, 2, 1]), (2, [2, 2, 1]));
    let request = CaseRequest::new(
        "literal-transport",
        ("matmul", "1.0.0"),
        (
            vec![],
            crate::Fixture::new(bases, tensors).encode().unwrap(),
        ),
    )
    .with_timing(ticket);

    (request, ticket, expected)
}

#[test]
fn literal_matmul_request_materializes_exact_input_bits() {
    let (request, ticket, expected) = literal_test_request();

    let operands = operands_from(&CandidateRegistry::seed().unwrap(), &request, ticket).unwrap();
    let tensors = materialize(&operands).unwrap();

    for (tensor, expected) in tensors.iter().zip(expected) {
        assert_eq!(tensor.shape(), [2, 2]);
        assert_eq!(
            tensor
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn literal_matmul_refuses_mismatched_shapes_views_patterns_and_aliases() {
    let (request, ticket, _) = literal_test_request();

    assert!(
        super::super::literal_matmul_fixture(
            &request,
            ticket.with_shape((2, [1, 4, 1]), (2, [2, 2, 1]))
        )
        .is_err()
    );
    assert!(
        super::super::literal_matmul_fixture(
            &request,
            ticket.with_pattern(TimingPattern::Transposed)
        )
        .is_err()
    );

    let fixture = crate::Fixture::decode(request.fixture()).unwrap();
    let reverse = fixture.clone().with_reversed_last_axis(0).encode().unwrap();
    let reverse = CaseRequest::new("reversed", ("matmul", "1.0.0"), (vec![], reverse));
    assert!(super::super::literal_matmul_fixture(&reverse, ticket).is_err());

    let original = &fixture.tensors()[0];
    let alias = crate::FixtureTensor::new(
        "alias",
        crate::TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![8, 4],
            byte_offset: 0,
        },
        crate::TensorIdentity {
            base_id: original.base_id().into(),
            leaf_id: original.leaf_id().map(str::to_owned),
            view_recipe: crate::ViewRecipe::Identity,
        },
    );

    let alias = crate::Fixture::new(fixture.bases().to_vec(), vec![original.clone(), alias])
        .encode()
        .unwrap();
    let alias = CaseRequest::new("aliased", ("matmul", "1.0.0"), (vec![], alias));

    assert!(
        super::super::literal_matmul_fixture(&alias, ticket)
            .unwrap_err()
            .to_string()
            .contains("distinct")
    );
}

pub(in crate::worker) fn literal_mlp_request() -> (CaseRequest, crate::ml_workload::WorkloadSpec) {
    use train_station_examples::layers::Activation;
    use train_station_examples::optimizers::AdamWSettings;

    use crate::ml_workload::{
        MlpOptimizer, MlpSpec, Precision, Workload, WorkloadSpec, words_to_bytes,
    };

    let spec = WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Mlp(MlpSpec {
            widths: [2, 3, 1],
            activation: Activation::Gelu,
            batches: vec![1, 2],
            update_batches: Vec::new(),
            settings: MlpOptimizer::AdamW(AdamWSettings {
                learning_rate: 0.05,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-6,
                weight_decay: 0.2,
                amsgrad: false,
            }),
            unused_parameter: false,
            zero_gate: false,
            skip_zero_grad: false,
            adagrad_clock_offset: false,
        }),
    };

    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, input) in spec.input_specs().into_iter().enumerate() {
        let name = format!("mlp{ordinal}");
        let count = input.shape.iter().product::<usize>();
        let mut strides = vec![4isize; input.shape.len()];
        for axis in (1..strides.len()).rev() {
            strides[axis - 1] = strides[axis] * input.shape[axis] as isize;
        }
        bases.push(crate::StorageBase::new(
            &name,
            input.shape.clone(),
            (0..count)
                .flat_map(|index| {
                    if index == 0 && ordinal == 0 {
                        -0.0f32
                    } else {
                        ((index + ordinal) % 7) as f32 * 0.125 - 0.375
                    }
                    .to_le_bytes()
                })
                .collect(),
        ));
        tensors.push(crate::FixtureTensor::new(
            &name,
            crate::TensorLayout {
                shape: input.shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: name.clone(),
                leaf_id: None,
                view_recipe: crate::ViewRecipe::Identity,
            },
        ));
    }

    let ticket = TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
        .with_tracking(0)
        .with_warmup(1);

    (
        CaseRequest::new(
            "literal-mlp",
            ("graph_probe", "1.0.0"),
            (
                words_to_bytes(&spec.to_words().unwrap()),
                crate::Fixture::new(bases, tensors).encode().unwrap(),
            ),
        )
        .with_timing(ticket),
        spec,
    )
}

#[test]
fn literal_mlp_imports_every_byte_and_fresh_four_update_sessions_retire() {
    let (request, spec) = literal_mlp_request();

    let ticket = request.timing().unwrap();
    let registry = CandidateRegistry::seed().unwrap();
    let operands = operands_from(&registry, &request, ticket).unwrap();

    let fixture = crate::Fixture::decode(request.fixture()).unwrap();
    assert_eq!(operands.len(), 20);

    let runtime = super::super::super::runtime_for(1).unwrap();
    runtime.enter(|| {
        let tensors = materialize(&operands).unwrap();
        for (tensor, base) in tensors.iter().zip(fixture.bases()) {
            let actual: Vec<_> = tensor
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            assert_eq!(actual, base.bytes());
        }

        let initial = runtime.memory_stats().requested_live_bytes();
        let expected = crate::ml_workload::pack(&spec, &tensors).unwrap();
        assert_eq!(expected.len(), spec.pack_len());
        let mut session = crate::ml_workload::Session::new(&spec, &tensors).unwrap();
        let mut offset = 0;
        for step in 0..4 {
            let update = session.update().unwrap();

            let length: usize = spec
                .layout()
                .iter()
                .filter(|segment| segment.step == step)
                .map(|segment| segment.len)
                .sum();
            assert_eq!(update.len(), length);
            assert_eq!(update, expected[offset..offset + length]);
            offset += length;
        }

        assert!(session.update().is_err());
        drop(session);

        let mut highwater = 0;
        for _ in 0..32 {
            assert_eq!(crate::ml_workload::pack(&spec, &tensors).unwrap(), expected);
            let stats = runtime.memory_stats();
            assert_eq!(stats.requested_live_bytes(), initial);
            highwater = highwater.max(stats.backing_charge());
        }
        assert!(
            highwater < 2 * 1024 * 1024,
            "small MLP retains bounded pool capacity"
        );

        drop(tensors);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    });

    let outcome = super::super::super::execute(&registry, &request).unwrap();
    let crate::worker::WorkerOutcome::Timed { facts, .. } = outcome else {
        panic!("timed MLP")
    };
    assert_eq!(facts.output_bytes(), spec.pack_len() as u64 * 4);
    assert!(facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside());
}

#[test]
#[allow(clippy::print_stdout)]
fn leaf_update_packs_match_bits_across_bound_runtime_budgets() {
    let (_, mut spec) = literal_mlp_request();

    let mut expected = std::collections::HashMap::new();
    for workers in [1, 4] {
        let runtime = super::super::super::runtime_for(workers).unwrap();
        let mut maximum_admitted = 0;

        runtime.enter(|| {
            for large in [false, true] {
                for skip_reset in [false, true] {
                    let crate::ml_workload::Workload::Mlp(body) = &mut spec.workload else {
                        unreachable!()
                    };
                    body.widths = if large { [64, 256, 16] } else { [2, 3, 1] };
                    body.batches = if large { vec![128, 127] } else { vec![1, 2] };
                    body.skip_zero_grad = skip_reset;

                    let inputs: Vec<_> = spec
                        .input_specs()
                        .iter()
                        .enumerate()
                        .map(|(ordinal, input)| {
                            train_station::Tensor::from_iter(
                                (0..input.shape.iter().product::<usize>())
                                    .map(|index| ((index + ordinal) % 7) as f32 * 0.125 - 0.375),
                                &input.shape,
                            )
                            .unwrap()
                        })
                        .collect();

                    let initial = runtime.memory_stats().requested_live_bytes();
                    let pack = runtime.with_dispatch_trace(512, || {
                        crate::ml_workload::pack(&spec, &inputs).unwrap()
                    });

                    for path in runtime.selected_paths() {
                        assert!(path.workers() <= workers);
                        maximum_admitted = maximum_admitted.max(path.workers());
                    }

                    let bits: Vec<_> = pack.into_iter().map(f32::to_bits).collect();
                    let previous = expected
                        .entry((large, skip_reset))
                        .or_insert_with(|| bits.clone());
                    assert_eq!(
                        *previous, bits,
                        "bound-budget reset and accumulation bits must agree"
                    );
                    assert_eq!(runtime.memory_stats().requested_live_bytes(), initial);
                    drop(inputs);
                    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
                }
            }
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        println!(
            "h7_mlp_configuration\tbudget={workers}\tmaximum_admitted={maximum_admitted}\tcells=4\tpost_live=0\tpost_trim=0"
        );
    }
}

#[test]
fn literal_mlp_refuses_outer_backward_shadow_ping_and_malformed_inputs() {
    let (request, mut spec) = literal_mlp_request();

    let ticket = request.timing().unwrap();

    for bad in [
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0),
        TimingTicket::new(TimingScope::ForwardCold, 1, 1).with_tracking(0),
        ticket.with_tracking(1),
        ticket.with_pattern(TimingPattern::Transposed),
        ticket.with_owners(2),
    ] {
        assert!(super::super::literal_workload_fixture(&request, bad).is_err());
    }

    let fixture = crate::Fixture::decode(request.fixture()).unwrap();
    let remake = |attributes, fixture| {
        CaseRequest::new("bad-mlp", ("graph_probe", "1.0.0"), (attributes, fixture))
    };

    for bad in [
        request.clone().with_run_kind(crate::worker::RunKind::Vjp),
        request.clone().with_seed(crate::worker::EncodedTensor::new(
            vec![],
            1.0f32.to_le_bytes().to_vec(),
        )),
        request.clone().with_force_path("add_scalar", "1.0.0"),
    ] {
        assert!(super::super::literal_workload_fixture(&bad, ticket).is_err());
    }

    for bad in [
        crate::Fixture::new(
            fixture.bases()[1..].to_vec(),
            fixture.tensors()[1..].to_vec(),
        ),
        fixture.clone().with_reversed_last_axis(0),
        crate::Fixture::new(Vec::new(), Vec::new()),
        fixture.clone().with_output_ordinals(vec![1]),
    ] {
        assert!(
            super::super::literal_workload_fixture(
                &remake(request.attributes().to_vec(), bad.encode().unwrap()),
                ticket
            )
            .is_err()
        );
    }

    for attributes in [
        vec![19, 0, 0, 0, 0],
        crate::ml_workload::words_to_bytes(&crate::ml_workload::ping_words()),
    ] {
        assert!(
            super::super::literal_workload_fixture(
                &remake(attributes, request.fixture().to_vec()),
                ticket
            )
            .is_err()
        );
    }

    spec.precision = crate::ml_workload::Precision::F64Shadow;
    assert!(
        super::super::literal_workload_fixture(
            &remake(
                crate::ml_workload::words_to_bytes(&spec.to_words().unwrap()),
                request.fixture().to_vec()
            ),
            ticket
        )
        .is_err()
    );
}

#[test]
fn literal_mlp_refuses_wrong_dtypes_shapes_and_shared_or_tracked_storage() {
    let (request, _) = literal_mlp_request();
    let ticket = request.timing().unwrap();
    let fixture = crate::Fixture::decode(request.fixture()).unwrap();

    for fault in 0..4 {
        let mut bases = fixture.bases().to_vec();
        let mut tensors = fixture.tensors().to_vec();
        let original = &tensors[0];
        let mut layout = crate::TensorLayout {
            shape: original.shape().to_vec(),
            byte_strides: original.byte_strides().to_vec(),
            byte_offset: 0,
        };
        let mut identity = crate::TensorIdentity {
            base_id: original.base_id().into(),
            leaf_id: None,
            view_recipe: crate::ViewRecipe::Identity,
        };

        match fault {
            0 => {
                bases[0] = crate::StorageBase::typed(
                    bases[0].id(),
                    "i32",
                    (bases[0].shape().to_vec(), bases[0].bytes().to_vec()),
                );
            }
            1 => {
                layout.shape.reverse();
                layout.byte_strides = vec![layout.shape[1] as isize * 4, 4];
            }
            2 => {
                identity.base_id = tensors[1].base_id().into();
            }
            3 => {
                identity.leaf_id = Some("tracked".into());
            }
            _ => unreachable!(),
        }

        tensors[0] = crate::FixtureTensor::new("bad-input", layout, identity);
        let bad = CaseRequest::new(
            "malformed-mlp",
            ("graph_probe", "1.0.0"),
            (
                request.attributes().to_vec(),
                crate::Fixture::new(bases, tensors).encode().unwrap(),
            ),
        );

        assert!(super::super::literal_workload_fixture(&bad, ticket).is_err());
    }
}

#[test]
fn literal_mlp_timing_receipts_reject_missing_work_and_fence() {
    use crate::worker::{TimingMutant, WorkerOutcome};

    let (request, _) = literal_mlp_request();
    let registry = CandidateRegistry::seed().unwrap();

    for mutant in [
        TimingMutant::SkipWork,
        TimingMutant::ReuseReady,
        TimingMutant::OmitFence,
        TimingMutant::MaterializeInsideTimer,
    ] {
        let ticket = request.timing().unwrap().with_mutant(mutant);
        let WorkerOutcome::Timed { facts, .. } =
            super::super::super::execute(&registry, &request.clone().with_timing(ticket)).unwrap()
        else {
            panic!("timed MLP")
        };

        assert!(
            facts.work_skipped()
                || facts.reused_ready()
                || !facts.fence_observed()
                || facts.materialized_inside()
        );

        let verdict = crate::benchmark::judge(crate::benchmark::Gate {
            skipped: facts.work_skipped(),
            reused_ready: facts.reused_ready(),
            fence_omitted: !facts.fence_observed(),
            materialized_inside: facts.materialized_inside(),
            ..crate::benchmark::Gate::clear()
        });
        assert!(!verdict.speed_eligible && !verdict.oracle_eligible);
    }
}
