//! Complete-update intake and retirement without starting a timing block.

use train_station::Bool;

use crate::ml_workload::{MaskKind, Precision, words_to_bytes};
use crate::worker::{CandidateRegistry, CaseRequest, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

mod support;

use support::{cnn_specs, fixture, request, spec};

#[test]
fn transformer_intake_preserves_typed_bytes_and_rejects_seeded_snapshots() {
    let spec = spec(MaskKind::Explicit);
    let fixture = fixture(&spec);
    let mut bases = fixture.bases().to_vec();
    let index = bases.iter().position(|base| base.dtype() == "i64").unwrap();

    // Transport must be exact even when execution would reject out-of-vocabulary indices.
    bases[index] = StorageBase::typed(
        bases[index].id(),
        "i64",
        (
            bases[index].shape().to_vec(),
            [16_777_217i64, i64::MIN + 1]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ),
    );

    let fixture = Fixture::new(bases, fixture.tensors().to_vec());
    let request = request(&spec, &fixture);
    let ticket = request.timing().unwrap();
    let literal = super::super::candidate_fixture(&request, ticket)
        .unwrap()
        .unwrap();
    assert_eq!(literal, fixture);

    assert_eq!(
        super::super::fixture_snapshot(&request, false).unwrap(),
        (fixture.clone(), None)
    );
    assert!(super::super::fixture_snapshot(&request, true).is_err());

    let registry = CandidateRegistry::seed().unwrap();
    let runtime = super::super::runtime_for(1).unwrap();

    runtime.enter(|| {
        let call = super::super::Call {
            registry: &registry,
            request: &request,
            runtime: &runtime,
            operands: &[],
            literal: Some(&literal),
        };

        let tensors = super::super::materialize_call(call).unwrap();
        for (tensor, base) in tensors.iter().zip(fixture.bases()) {
            let bytes: Vec<_> = match base.dtype() {
                "f32" => tensor
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
                "i64" => tensor
                    .to_vec::<i64>()
                    .unwrap()
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
                "bool" => tensor
                    .to_vec::<Bool>()
                    .unwrap()
                    .into_iter()
                    .map(|value| value.0)
                    .collect(),
                _ => unreachable!(),
            };
            assert_eq!(bytes, base.bytes());
        }
        drop(tensors);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    });
}

#[test]
fn complete_update_calls_retire_graphs_gradients_state_and_final_output() {
    let registry = CandidateRegistry::seed().unwrap();
    let mlp = super::super::inputs::literal_mlp_request();

    let mut panel = vec![mlp];
    for mask in [MaskKind::Causal, MaskKind::FusedCausal, MaskKind::Explicit] {
        let spec = spec(mask);
        let fixture = fixture(&spec);
        let request = request(&spec, &fixture);
        panel.push((request, spec));
    }

    for spec in cnn_specs() {
        panel.push((request(&spec, &fixture(&spec)), spec));
    }

    for (request, spec) in panel {
        let mut bits = None;
        for workers in [1, 4] {
            let ticket = request.timing().unwrap();
            let ticket = TimingTicket::new(ticket.scope(), 1, workers)
                .with_tracking(0)
                .with_warmup(0);

            let literal = super::super::candidate_fixture(&request, ticket)
                .unwrap()
                .unwrap();
            let runtime = super::super::runtime_for(workers).unwrap();

            runtime.enter(|| {
                let call = super::super::Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&literal),
                };

                let mut hold = super::super::setup_hold(call, ticket).unwrap();
                let live = runtime.memory_stats().requested_live_bytes();
                let mut session = crate::ml_workload::Session::new(&spec, &hold.prepared).unwrap();
                let mut expected = Vec::new();

                for step in 0..4 {
                    let update = session.update().unwrap();
                    let length: usize = spec
                        .layout()
                        .iter()
                        .filter(|segment| segment.step == step)
                        .map(|segment| segment.len)
                        .sum();
                    assert_eq!(update.len(), length);
                    expected.extend(update);
                }

                assert!(session.update().is_err());
                drop(session);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
                assert_eq!(expected.len(), spec.pack_len());
                assert!(expected.iter().all(|value| value.is_finite()));
                let expected: Vec<_> = expected.iter().map(|value| value.to_bits()).collect();

                if let Some(previous) = &bits {
                    assert_eq!(&expected, previous);
                }
                bits = Some(expected.clone());

                for _ in 0..3 {
                    let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                    assert_eq!(iteration.tensors.len(), 1);
                    let actual: Vec<_> = iteration.tensors[0]
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    assert_eq!(actual, expected);
                    super::super::finish_call(ticket, (&hold, iteration)).unwrap();
                    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
                    assert!(hold.prepared.iter().all(|tensor| tensor.grad().is_none()));
                }

                drop(hold);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            });

            runtime.trim_memory();
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
        }
    }
}

#[test]
fn shorter_scopes_are_refused_for_cnn_and_transformer_intake() {
    use crate::ml_workload::Scope;

    let mut specs = cnn_specs();
    specs.push(spec(MaskKind::Explicit));
    for spec in specs {
        let fixture = fixture(&spec);
        let complete = request(&spec, &fixture);
        let ticket = complete.timing().unwrap();

        assert!(super::super::candidate_fixture(&complete, ticket).is_ok());
        for scope in [Scope::Forward, Scope::ForwardBackward] {
            let shorter = CaseRequest::new(
                "literal-training-scope",
                ("graph_probe", "1.0.0"),
                (
                    words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
                    fixture.encode().unwrap(),
                ),
            )
            .with_timing(ticket);
            assert!(super::super::candidate_fixture(&shorter, ticket).is_err());
        }
    }
}

#[test]
fn transformer_intake_refuses_wrong_typed_layouts_and_outer_backward() {
    let spec = spec(MaskKind::Explicit);
    let fixture = fixture(&spec);
    let request = request(&spec, &fixture);
    let ticket = request.timing().unwrap();

    for bad in [
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0),
        TimingTicket::new(TimingScope::ForwardCold, 1, 1).with_tracking(0),
        ticket.with_tracking(1),
        ticket.with_owners(2),
        ticket.with_pattern(crate::worker::TimingPattern::Transposed),
    ] {
        assert!(super::super::candidate_fixture(&request, bad).is_err());
    }

    for dtype in ["i64", "bool"] {
        let index = fixture
            .bases()
            .iter()
            .position(|base| base.dtype() == dtype)
            .unwrap();

        for fault in 0..5 {
            let mut bases = fixture.bases().to_vec();
            let mut tensors = fixture.tensors().to_vec();
            let tensor = &tensors[index];
            let mut layout = TensorLayout {
                shape: tensor.shape().to_vec(),
                byte_strides: tensor.byte_strides().to_vec(),
                byte_offset: 0,
            };
            let mut identity = TensorIdentity {
                base_id: tensor.base_id().into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            };

            match fault {
                0 => {
                    bases[index] = StorageBase::typed(
                        bases[index].id(),
                        "u8",
                        (
                            bases[index].shape().to_vec(),
                            vec![0; bases[index].shape().iter().product()],
                        ),
                    )
                }
                1 => layout.byte_strides.fill(0),
                2 => identity.base_id = tensors[0].base_id().into(),
                3 => identity.leaf_id = Some("tracked".into()),
                4 => layout.shape[0] += 1,
                _ => unreachable!(),
            }

            tensors[index] = FixtureTensor::new("bad", layout, identity);

            let bad = CaseRequest::new(
                "bad",
                ("graph_probe", "1.0.0"),
                (
                    request.attributes().to_vec(),
                    Fixture::new(bases, tensors).encode().unwrap(),
                ),
            );

            assert!(
                super::super::candidate_fixture(&bad, ticket).is_err(),
                "{dtype} fault {fault}"
            );
        }
    }
}

#[test]
fn cnn_intake_refuses_outer_backward_wrong_steps_and_precision() {
    let mut spec = cnn_specs().remove(0);
    let fixture = fixture(&spec);
    let valid = request(&spec, &fixture);
    let ticket = valid.timing().unwrap();
    assert_eq!(
        super::super::candidate_fixture(&valid, ticket).unwrap(),
        Some(fixture.clone())
    );

    for bad in [
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1).with_tracking(0),
        ticket.with_tracking(1),
        ticket.with_owners(2),
    ] {
        assert!(super::super::candidate_fixture(&valid, bad).is_err());
    }

    spec.steps = 3;
    assert!(super::super::candidate_fixture(&request(&spec, &fixture), ticket).is_err());
    spec.steps = 4;
    spec.precision = Precision::F64Shadow;
    assert!(super::super::candidate_fixture(&request(&spec, &fixture), ticket).is_err());
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn training_native_literal_calls_match_ordinary_updates_without_clocks() {
    use crate::worker::ffi::{
        ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
        PART_METADATA, PART_VALUES, RunDescriptor,
    };
    use crate::worker::native::owned_literal_inputs;

    let panel = [MaskKind::Causal, MaskKind::FusedCausal, MaskKind::Explicit]
        .into_iter()
        .map(spec)
        .chain(cnn_specs());

    for spec in panel {
        let request = request(&spec, &fixture(&spec));
        let (literal, completed) =
            super::super::native_fixture(&request, request.timing().unwrap()).unwrap();
        assert!(completed, "native final-output retirement must be selected");

        let fixture = literal.unwrap();
        let owned = owned_literal_inputs(&fixture, 0).unwrap();
        assert!(
            owned
                .descriptors
                .iter()
                .all(|input| input.requires_grad == 0)
        );

        let crate::worker::WorkerOutcome::Outputs(expected) =
            crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
                .unwrap()
        else {
            panic!("ordinary native workload did not complete");
        };

        let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
        let case = context
            .prepare(&CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                recipe_id: crate::worker::RecipeId::GraphProbe.as_u32(),
                input_count: owned.descriptors.len() as u32,
                inputs: owned.descriptors.as_ptr(),
                attributes: request.attributes().as_ptr(),
                attributes_bytes: request.attributes().len() as u64,
            })
            .unwrap();

        for _ in 0..3 {
            let result = case.run(&RunDescriptor::forward()).unwrap();

            let bytes = result
                .export(ExportQuery {
                    ordinal: 0,
                    part: PART_VALUES,
                })
                .unwrap();
            assert_eq!(bytes.len(), spec.pack_len() * 4);
            assert_eq!(bytes, expected[0].bytes());
            drop(result);

            let result = case.run(&RunDescriptor::forward_timed()).unwrap();
            let metadata = result
                .export(ExportQuery {
                    ordinal: 0,
                    part: PART_METADATA,
                })
                .unwrap();

            let expected_metadata = [
                crate::worker::ffi::DTYPE_F32.to_le_bytes().to_vec(),
                1u32.to_le_bytes().to_vec(),
                (spec.pack_len() as u64).to_le_bytes().to_vec(),
            ]
            .concat();
            assert_eq!(metadata, expected_metadata);

            assert!(
                result
                    .export(ExportQuery {
                        ordinal: 0,
                        part: PART_VALUES
                    })
                    .is_err()
            );

            drop(result);
        }

        drop(case);
        drop(context);
        drop(owned);
    }
}
