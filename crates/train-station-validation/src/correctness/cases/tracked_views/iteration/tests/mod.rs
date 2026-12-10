use std::path::PathBuf;

use train_station::{BackwardOptions, Tensor};

use crate::contract::{SelectWords, ValidationOperation};
use crate::correctness::cases::tracked_views::{
    IterAxisValidation, ViewScenario, cases, packed_strides, scenarios,
};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::oracle::tracked_views::{gradients, output};
use crate::fixture::width_of_name;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, MathMode, ProtocolLimits,
    RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn encode(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn seed_tensor(scenario: &ViewScenario) -> Tensor {
    let seed = scenario.seed();
    let dtype = scenario.seed_dtype();
    let shape = scenario.output_shape.clone();

    Fixture::new(
        vec![StorageBase::typed(
            "seed",
            dtype,
            (shape.clone(), seed.bytes().to_vec()),
        )],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                byte_strides: packed_strides(&shape, width_of_name(dtype)),
                shape,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
    .import()
    .unwrap()
    .remove(0)
}

fn local(scenario: &ViewScenario) -> (EncodedTensor, Vec<GradSlot>) {
    let imported = scenario
        .fixture()
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = IterAxisValidation::candidate(
        &SelectWords {
            dim: scenario.words[0],
            index: scenario.words[1],
        },
        &imported.inputs,
    )
    .unwrap();
    let actual = encode(&outputs[0]);

    outputs[0]
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed_tensor(scenario).cast(outputs[0].dtype()).unwrap())
                .with_retain(false),
        )
        .unwrap();

    let gradient = imported.leaves[0].as_ref().unwrap().grad().unwrap();
    (actual, vec![GradSlot::Defined(encode(&gradient))])
}

#[test]
fn iter_axis_cases_execute_native_dtype_vjps_against_independent_coordinate_maps() {
    let selected = scenarios("iter_axis");
    assert_eq!(selected.len(), 25);
    assert_eq!(cases("iter_axis").len(), 50);

    for scenario in selected {
        let (actual, actual_gradients) = local(&scenario);
        let expected = output(&scenario.fixture(), "select", &scenario.attributes());
        let expected_gradients = gradients(
            &scenario.fixture(),
            "select",
            (&scenario.attributes(), &scenario.seed()),
        );

        assert!(judge_outputs(&[actual], &expected), "{}", scenario.name);
        assert!(
            judge_grads(&actual_gradients, &expected_gradients),
            "{}",
            scenario.name
        );
    }
}

#[test]
fn iter_axis_adapter_reports_rank_axis_and_item_index_errors() {
    let input = Tensor::from_iter([1.0f64, 2.0], &[2]).unwrap();
    for (dim, index) in [(2, 0), (0, 2), (0, -3)] {
        assert!(
            IterAxisValidation::candidate(
                &SelectWords { dim, index },
                std::slice::from_ref(&input)
            )
            .is_err()
        );
    }

    assert!(IterAxisValidation::candidate(&SelectWords { dim: 0, index: 0 }, &[]).is_err());

    let scalar = Tensor::scalar(1.0f64).unwrap();
    assert!(IterAxisValidation::candidate(&SelectWords { dim: 0, index: 0 }, &[scalar]).is_err());
}

#[test]
#[ignore = "requires TS90_CANDIDATE_WORKER and source-matched TS90_REFERENCE_WORKER"]
fn iter_axis_seeded_native_vjps_match_selected_unbind_outputs() {
    let path = PathBuf::from(std::env::var_os("TS90_REFERENCE_WORKER").expect("reference worker"));
    let candidate_path =
        PathBuf::from(std::env::var_os("TS90_CANDIDATE_WORKER").expect("candidate worker"));
    let mut checked = 0;

    for threads in [1, 4] {
        let settings = WorkerSettings::new(threads, MathMode::Strict, ProtocolLimits::DEFAULT)
            .with_timeout_milliseconds(120_000);
        let mut candidate = IsolatedWorker::spawn(
            &candidate_path,
            WorkerConfiguration::new(WorkerRole::Candidate, BackendKind::Cpu, settings).unwrap(),
        )
        .unwrap();
        let mut reference = IsolatedWorker::spawn(
            &path,
            WorkerConfiguration::new(WorkerRole::Reference, BackendKind::Cpu, settings).unwrap(),
        )
        .unwrap();

        candidate.handshake(WorkerRole::Candidate).unwrap();
        reference.handshake(WorkerRole::Reference).unwrap();

        for scenario in scenarios("iter_axis") {
            let (actual, actual_gradients) = local(&scenario);

            // ATen unbind returns select(dim, i) for each i (TensorShape.cpp v2.14.0).
            let request = CaseRequest::new(
                &scenario.name,
                ("iter_axis", "1.0.0"),
                (scenario.attributes(), scenario.fixture().encode().unwrap()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed());

            for worker in [&mut candidate, &mut reference] {
                let WorkerOutcome::Checked { outputs, grads, .. } =
                    worker.execute(&request).unwrap()
                else {
                    panic!("selected unbind output did not produce a checked VJP");
                };

                assert_eq!(
                    outputs.as_slice(),
                    std::slice::from_ref(&actual),
                    "{} threads={threads}",
                    scenario.name
                );
                assert!(
                    judge_grads(&actual_gradients, &grads),
                    "{} threads={threads}",
                    scenario.name
                );
            }

            checked += 1;
        }

        candidate.shutdown().unwrap();
        reference.shutdown().unwrap();
    }

    assert_eq!(checked, 50);
}
