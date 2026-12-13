//! Exact fixture transport and seed admission, without collecting clocks.

use crate::worker::{CaseRequest, EncodedTensor, RunKind, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(dtype: &str, bytes: Vec<u8>, tracked: bool) -> Fixture {
    let width = crate::fixture::width_of_name(dtype) as isize;
    Fixture::new(
        vec![StorageBase::typed("input", dtype, (vec![2], bytes))],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: vec![2],
                byte_strides: vec![width],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: tracked.then(|| "input".into()),
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

fn request(operation: &str, fixture: &Fixture, scope: TimingScope) -> CaseRequest {
    let attributes = if operation == "rms_norm" {
        crate::contract::NormalizationWords([1, 0, 1e-5f64.to_bits()]).encode()
    } else {
        vec![]
    };
    CaseRequest::new(
        "typed-exact",
        (operation, "1.0.0"),
        (attributes, fixture.encode().unwrap()),
    )
    .with_timing(
        TimingTicket::new(scope, 1, 1)
            .with_tracking(0)
            .with_shape((1, [2, 1, 1]), (0, [1, 1, 1])),
    )
}

#[test]
fn typed_fixture_preserves_high_integer_bits_without_f32_generation() {
    let bytes = [i64::MAX.to_le_bytes(), i64::MIN.to_le_bytes()].concat();

    let fixture = fixture("i64", bytes.clone(), false);
    let request = request("abs_int", &fixture, TimingScope::ForwardWarm);
    let actual = super::super::typed_fixture(&request, request.timing().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(actual.encode().unwrap(), request.fixture());
    assert_eq!(
        actual.import().unwrap()[0].to_vec::<i64>().unwrap(),
        [i64::MAX, i64::MIN]
    );
    assert_eq!(actual.bases()[0].bytes(), bytes);

    let wrong_shape = request.clone().with_timing(
        request
            .timing()
            .unwrap()
            .with_shape((1, [1, 1, 1]), (0, [1, 1, 1])),
    );
    assert!(super::super::typed_fixture(&wrong_shape, wrong_shape.timing().unwrap()).is_err());
}

#[test]
fn typed_fixture_requires_complete_output_ordinals_and_matching_lifecycle() {
    let fixture = fixture(
        "i64",
        [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
        false,
    );

    let request = request("min_dim", &fixture, TimingScope::ForwardWarm);
    assert!(super::super::typed_fixture(&request, request.timing().unwrap()).is_err());
    let both = fixture.clone().with_output_ordinals(vec![0, 1]);
    let request = self::request("min_dim", &both, TimingScope::ForwardWarm);
    assert!(
        super::super::typed_fixture(&request, request.timing().unwrap())
            .unwrap()
            .is_some()
    );

    for scope in [
        TimingScope::ProcessCold,
        TimingScope::ForwardCold,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
    ] {
        let wrong = request.clone().with_timing(
            TimingTicket::new(scope, 1, 1)
                .with_tracking(0)
                .with_shape((1, [2, 1, 1]), (0, [1, 1, 1])),
        );
        assert!(super::super::typed_fixture(&wrong, wrong.timing().unwrap()).is_err());
    }
}

#[test]
fn typed_fixture_and_graph_keep_the_explicit_nonunit_seed() {
    let fixture = fixture(
        "f64",
        [1f64.to_le_bytes(), 2f64.to_le_bytes()].concat(),
        true,
    );

    let request = request("rms_norm", &fixture, TimingScope::ForwardBackward)
        .with_run_kind(RunKind::Vjp)
        .with_seed(EncodedTensor::new(
            vec![2],
            [0.5f64.to_le_bytes(), (-2f64).to_le_bytes()].concat(),
        ));

    let ticket = request.timing().unwrap().with_tracking(1);
    let request = request.with_timing(ticket);
    let literal = super::super::typed_fixture(&request, ticket)
        .unwrap()
        .unwrap();
    assert_eq!(literal.encode().unwrap(), request.fixture());

    let runtime = super::super::super::runtime_for(1).unwrap();
    let registry = crate::worker::CandidateRegistry::seed().unwrap();

    runtime.enter(|| {
        let graph = super::super::super::build_graph(
            super::super::super::Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &[],
                literal: Some(&literal),
            },
            &[],
        )
        .unwrap();
        assert_eq!(graph.seed.to_vec::<f64>().unwrap(), [0.5, -2.0]);
        super::super::super::run_backward((&graph.output, &graph.seed), false).unwrap();
        assert!(graph.inputs[0].grad().is_some());
    });

    let missing = request.clone().with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
            .with_tracking(0)
            .with_shape((1, [2, 1, 1]), (0, [1, 1, 1])),
    );
    assert!(super::super::typed_fixture(&missing, missing.timing().unwrap()).is_err());

    let wrong = request.clone().with_run_kind(RunKind::Forward);
    assert!(super::super::typed_fixture(&wrong, ticket).is_err());
}
