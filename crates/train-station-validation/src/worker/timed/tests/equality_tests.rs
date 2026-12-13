//! Exact intake and completion checks for the detached equality timing scope.

use super::super::{Call, CandidateRegistry, equality::literal_binary_fixture, materialize_call};
use crate::correctness::half_equality::{matches, scenarios};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous, controls};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[test]
fn half_equality_exact_intake_snapshot_and_candidate_pins() {
    let registry = CandidateRegistry::seed().unwrap();

    let runtime = super::super::runtime_for(1).unwrap();
    let mut checked = 0;

    for row in scenarios() {
        if row
            .fixture
            .tensors()
            .iter()
            .any(|input| input.shape().len() > 3)
        {
            continue;
        }

        let request = comparison_request("eq", &row.fixture);
        let fixture = literal_binary_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(fixture.encode().unwrap(), row.fixture.encode().unwrap());

        assert_eq!(
            super::super::fixture_snapshot(&request, false)
                .unwrap()
                .0
                .encode()
                .unwrap(),
            request.fixture()
        );
        assert!(super::super::fixture_snapshot(&request, true).is_err());

        runtime.enter(|| {
            let call = Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &[],
                literal: Some(&fixture),
            };
            let inputs = materialize_call(call).unwrap();
            let ordinary = row.fixture.import().unwrap();
            for (actual, expected) in inputs.iter().zip(&ordinary) {
                assert_eq!(actual.dtype(), expected.dtype());
                assert_eq!(actual.layout(), expected.layout());
                assert_eq!(
                    crate::worker::process::encode_tensor_bytes(actual).unwrap(),
                    crate::worker::process::encode_tensor_bytes(expected).unwrap()
                );
            }

            let mut hold = super::super::setup_hold(call, request.timing().unwrap());
            {
                let expected = row.accepted();
                let hold = hold.as_mut().unwrap();
                let (outputs, _, _) = super::super::invoke(call, &hold.prepared).unwrap();
                let actual = EncodedTensor::new(
                    outputs[0]
                        .shape()
                        .iter()
                        .map(|&dimension| dimension as u64)
                        .collect(),
                    crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap(),
                );
                assert!(
                    matches(expected, outputs[0].dtype().name(), &actual),
                    "{} prepared",
                    row.name
                );
            }

            let result = super::super::execute(&registry, &request);
            let WorkerOutcome::Timed { facts, .. } = result.unwrap() else {
                panic!("timed Eq");
            };
            assert_eq!(facts.output_bytes(), row.mathematical.bytes().len() as u64);
            assert!(
                facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside()
            );
        });

        checked += 1;
    }

    assert_eq!(checked, 278);
}

#[test]
fn half_equality_wide_literal_controls_cannot_round_through_f32() {
    for fixture in controls() {
        let request = comparison_request("eq", &fixture);
        let literal = literal_binary_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();

        let registry = CandidateRegistry::seed().unwrap();
        let runtime = super::super::runtime_for(1).unwrap();
        let result = runtime.enter(|| {
            let call = Call {
                registry: &registry,
                request: &request,
                runtime: &runtime,
                operands: &[],
                literal: Some(&literal),
            };

            let hold = super::super::setup_hold(call, request.timing().unwrap()).unwrap();
            super::super::invoke(call, &hold.prepared)
                .unwrap()
                .0
                .remove(0)
        });

        assert_eq!(
            result.to_vec::<train_station::Bool>().unwrap(),
            [train_station::Bool(1), train_station::Bool(0)]
        );
        assert_eq!(
            super::super::fixture_snapshot(&request, false)
                .unwrap()
                .0
                .encode()
                .unwrap(),
            fixture.encode().unwrap()
        );
    }
}

#[test]
fn half_equality_rejects_malformed_and_unsupported_clock_requests() {
    let fixture = controls().remove(0);

    let valid = comparison_request("eq", &fixture);
    let valid_ticket = valid.timing().unwrap();
    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![1, 0])),
        valid.clone().with_force_path("eq_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(valid_ticket.with_tracking(1)),
        valid.clone().with_timing(valid_ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(valid_ticket.with_pattern(TimingPattern::Transposed)),
        valid
            .clone()
            .with_timing(valid_ticket.with_shape((1, [3, 1, 1]), (1, [2, 1, 1]))),
        CaseRequest::new("missing", ("eq", "1.0.0"), (vec![], vec![])).with_timing(valid_ticket),
        CaseRequest::new(
            "version",
            ("eq", "2.0.0"),
            (vec![], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
        CaseRequest::new(
            "attrs",
            ("eq", "1.0.0"),
            (vec![1], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
    ];

    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        bad.push(valid.clone().with_timing(
            TimingTicket::new(scope, 1, 1).with_shape((1, [2, 1, 1]), (1, [2, 1, 1])),
        ));
    }

    for count in [1, 3] {
        let bases = (0..count)
            .map(|i| StorageBase::typed(format!("b{i}"), "f64", (vec![2], vec![0; 16])))
            .collect();
        let tensors = (0..count)
            .map(|i| contiguous(format!("t{i}"), format!("b{i}"), (&[2], 8)))
            .collect();
        bad.push(
            CaseRequest::new(
                "bad-count",
                ("eq", "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_timing(valid_ticket),
        );
    }

    let stale = FixtureTensor::new(
        "left",
        TensorLayout {
            shape: vec![2],
            byte_strides: vec![16],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "left".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    let stale = Fixture::new(
        fixture.bases().to_vec(),
        vec![stale, fixture.tensors()[1].clone()],
    );
    bad.push(comparison_request("eq", &stale));

    let registry = CandidateRegistry::seed().unwrap();

    for request in bad {
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap()).is_err(),
            "{}",
            request.case_id()
        );
        assert!(super::super::execute(&registry, &request).is_err());
        #[cfg(feature = "libtorch-reference")]
        assert!(crate::worker::probe_native_timed(&request).is_err());
    }
}

#[test]
fn half_equality_receipts_reject_missing_work_fence_and_retained_output() {
    let fixture = controls().remove(0);

    let request = comparison_request("eq", &fixture);
    let registry = CandidateRegistry::seed().unwrap();

    for mutant in [
        TimingMutant::SkipWork,
        TimingMutant::OmitFence,
        TimingMutant::ReuseReady,
        TimingMutant::MaterializeInsideTimer,
    ] {
        let request = request
            .clone()
            .with_timing(request.timing().unwrap().with_mutant(mutant));
        let WorkerOutcome::Timed { facts, .. } =
            super::super::execute(&registry, &request).unwrap()
        else {
            panic!("timed fault");
        };
        let verdict = crate::benchmark::judge(crate::benchmark::Gate {
            skipped: facts.work_skipped(),
            reused_ready: facts.reused_ready(),
            fence_omitted: !facts.fence_observed(),
            materialized_inside: facts.materialized_inside(),
            ..crate::benchmark::Gate::clear()
        });
        assert!(!verdict.speed_eligible && !verdict.oracle_eligible);
        assert!(
            facts.work_skipped()
                || !facts.fence_observed()
                || facts.reused_ready()
                || facts.materialized_inside()
        );
    }

    let runtime = super::super::runtime_for(1).unwrap();
    runtime.enter(|| {
        let inputs = fixture.import().unwrap();
        let baseline = runtime.memory_stats().requested_live_bytes();
        let output = inputs[0].eq(&inputs[1]).unwrap();
        output.eval().unwrap();
        let retained = output.clone();

        let fenced = super::super::Iteration::new(
            vec![output],
            super::super::IterationReceipt::forward(false),
        );
        super::super::finish(TimingMutant::None, fenced).unwrap();

        assert!(runtime.memory_stats().requested_live_bytes() > baseline);
        drop(retained);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), baseline);
    });
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_equality_native_literal_timing_and_exact_controls() {
    for fixture in controls() {
        let request = comparison_request("eq", &fixture);

        let owned = crate::worker::native::owned_literal_inputs(&fixture, 0).unwrap();
        for (bytes, base) in owned._bytes.iter().zip(fixture.bases()) {
            assert_eq!(bytes, base.bytes());
        }

        let output =
            crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
                .unwrap();
        let WorkerOutcome::Outputs(outputs) = output else {
            panic!("native exact output");
        };
        assert_eq!(outputs[0].bytes(), [1, 0]);

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("native Eq");
        };
        assert_eq!(facts.output_bytes(), 2);
        assert!(facts.fence_observed());
    }

    for row in scenarios()
        .into_iter()
        .filter(|row| row.name.contains("ieee_tail17") || row.name.contains("layout"))
    {
        let request = comparison_request("eq", &row.fixture);

        let outcome =
            crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
                .unwrap();
        let WorkerOutcome::Outputs(outputs) = outcome else {
            panic!("native output");
        };
        assert!(matches(row.native.as_ref().unwrap(), "bool", &outputs[0]));

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("native Eq");
        };
        assert_eq!(
            facts.output_bytes(),
            row.native.unwrap().bytes().len() as u64
        );
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn half_equality_bound_budgets_retain_no_live_or_reserved_backing() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut bits = std::collections::HashMap::new();

    for workers in [1, 4] {
        let runtime = super::super::runtime_for(workers).unwrap();

        let mut maximum = 0;
        let mut admitted = 0;
        runtime.enter(|| {
            for count in [0usize, 1, 17, 65537, 17, 1] {
                let source = controls().remove(0);
                let bases = source
                    .bases()
                    .iter()
                    .map(|base| {
                        StorageBase::typed(
                            base.id(),
                            base.dtype(),
                            (
                                vec![count],
                                (0..count)
                                    .flat_map(|i| {
                                        base.bytes()[(i % 2) * 8..(i % 2 + 1) * 8].iter().copied()
                                    })
                                    .collect(),
                            ),
                        )
                    })
                    .collect();

                let tensors = vec![
                    contiguous("left", "left", (&[count], 8)),
                    contiguous("right", "right", (&[count], 8)),
                ];

                let fixture = Fixture::new(bases, tensors);
                let request = comparison_request("eq", &fixture);
                let literal = literal_binary_fixture(&request, request.timing().unwrap())
                    .unwrap()
                    .unwrap();

                let call = Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&literal),
                };

                let hold = super::super::setup_hold(call, request.timing().unwrap()).unwrap();
                let initial = runtime.memory_stats().requested_live_bytes();

                let outputs = runtime.with_dispatch_trace(64, || {
                    let (outputs, _, _) = super::super::invoke(call, &hold.prepared).unwrap();
                    outputs[0].eval().unwrap();
                    outputs
                });

                let bytes = crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap();
                assert_eq!(
                    &bytes,
                    &(0..count).map(|i| u8::from(i % 2 == 0)).collect::<Vec<_>>()
                );
                assert_eq!(bits.entry(count).or_insert_with(|| bytes.clone()), &bytes);

                for path in runtime.selected_paths() {
                    admitted = admitted.max(path.workers());
                    assert!(path.workers() <= workers);
                }

                super::super::finish(
                    TimingMutant::None,
                    super::super::Iteration::new(
                        outputs,
                        super::super::IterationReceipt::forward(false),
                    ),
                )
                .unwrap();

                assert_eq!(runtime.memory_stats().requested_live_bytes(), initial);
                drop(hold);

                let stats = runtime.memory_stats();
                assert_eq!(stats.requested_live_bytes(), 0);
                assert_eq!(stats.backing_charge(), stats.installed_backing());
                maximum = maximum.max(stats.backing_charge());
                assert!(maximum < 32 * 1024 * 1024);
            }
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        println!(
            "half_equality_backing\tbudget={workers}\tadmitted={admitted}\tmax={maximum}\tlive=0\treserved=0\ttrim=0"
        );
    }
}

#[test]
fn half_equality_legacy_generated_cold_and_concurrent_paths_remain_usable() {
    let registry = CandidateRegistry::seed().unwrap();
    for (scope, owners) in [
        (TimingScope::ForwardCold, 0),
        (TimingScope::ProcessCold, 0),
        (TimingScope::ProcessCold, 2),
    ] {
        let ticket = TimingTicket::new(scope, 1, 1)
            .with_shape((1, [17, 1, 1]), (1, [17, 1, 1]))
            .with_owners(owners);
        let request =
            CaseRequest::new("legacy-eq", ("eq", "1.0.0"), (vec![], vec![])).with_timing(ticket);

        let WorkerOutcome::Timed { facts, .. } =
            super::super::execute(&registry, &request).unwrap()
        else {
            panic!("legacy Eq");
        };
        assert_eq!(facts.output_bytes(), 17);
        assert!(facts.fence_observed() && !facts.work_skipped());
    }
}
