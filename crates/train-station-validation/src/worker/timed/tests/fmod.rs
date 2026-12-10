//! Exact intake, per-row literal identity, candidate behavior and refusals for the detached
//! `fmod` literal timing rows. Generated `fmod` and `fmod_int` requests carry no
//! fixture and must keep their frozen path.

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous, ticket};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, StorageBase};

pub(in super::super) fn request(fixture: &Fixture) -> CaseRequest {
    comparison_request("fmod", fixture)
}

pub(in super::super) fn typed(
    (dtype, width): (&str, usize),
    dividends: &[f64],
    divisor: f64,
) -> Fixture {
    let bytes = |value: f64| -> Vec<u8> {
        match dtype {
            "f32" => (value as f32).to_le_bytes().to_vec(),
            "f64" => value.to_le_bytes().to_vec(),
            "f16" => train_station::F16::from_f64(value).0.to_le_bytes().to_vec(),
            _ => train_station::Bf16::from_f64(value)
                .0
                .to_le_bytes()
                .to_vec(),
        }
    };

    Fixture::new(
        vec![
            StorageBase::typed(
                "left",
                dtype,
                (
                    vec![dividends.len()],
                    dividends.iter().flat_map(|&value| bytes(value)).collect(),
                ),
            ),
            StorageBase::typed("right", dtype, (vec![1], bytes(divisor))),
        ],
        vec![
            contiguous("left", "left", (&[dividends.len()], width as isize)),
            contiguous("right", "right", (&[1], width as isize)),
        ],
    )
}

/// Dividends `7.5` and `-7.5` over the single divisor `2` leave `1.5` and `-1.5` (sign of the dividend).
fn float_fixture(dtype: &str, width: usize) -> Fixture {
    typed((dtype, width), &[7.5, -7.5], 2.0)
}

fn invoke_output(
    request: &CaseRequest,
    literal: &Fixture,
) -> Result<EncodedTensor, crate::ValidationError> {
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = super::super::runtime_for(1).unwrap();
    runtime.enter(|| {
        let call = Call {
            registry: &registry,
            request,
            runtime: &runtime,
            operands: &[],
            literal: Some(literal),
        };

        let hold = super::super::setup_hold(call, request.timing().unwrap())?;
        let (outputs, _, _) = super::super::invoke(call, &hold.prepared)?;

        Ok(EncodedTensor::new(
            outputs[0]
                .shape()
                .iter()
                .map(|&dimension| dimension as u64)
                .collect(),
            crate::worker::process::encode_tensor_bytes(&outputs[0])?,
        ))
    })
}

#[test]
fn a_fmod_row_with_a_fixture_is_a_literal_row_and_one_without_is_not() {
    for operation in ["eq", "ne", "lt", "le", "gt", "ge", "div_trunc"] {
        assert!(crate::worker::is_literal_binary_row(operation, false));
        assert!(crate::worker::is_literal_binary_row(operation, true));
    }

    assert!(!crate::worker::is_exact_literal_binary("fmod"));
    assert!(crate::worker::is_literal_binary_row("fmod", true));
    assert!(!crate::worker::is_literal_binary_row("fmod", false));

    for operation in [
        "fmod_int",
        "div_trunc_int",
        "add_f64",
        "mul_int",
        "fmod_f64",
    ] {
        assert!(!crate::worker::is_literal_binary_row(operation, true));
        assert!(!crate::worker::is_literal_binary_row(operation, false));
    }
}

#[test]
fn fmod_literal_reaches_the_clock_with_its_typed_bytes() {
    let fixture = float_fixture("f32", 4);
    let request = request(&fixture);
    let literal = literal_binary_fixture(&request, request.timing().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(literal.encode().unwrap(), fixture.encode().unwrap());

    let (snapshot, seed) = super::super::fixture_snapshot(&request, false).unwrap();
    assert!(seed.is_none());
    assert_eq!(snapshot.encode().unwrap(), request.fixture());
    assert!(super::super::fixture_snapshot(&request, true).is_err());

    let output = invoke_output(&request, &literal).unwrap();
    assert_eq!(output.shape(), [2]);
    assert_eq!(
        output.bytes(),
        [1.5f32.to_le_bytes(), (-1.5f32).to_le_bytes()].concat()
    );

    let registry = CandidateRegistry::seed().unwrap();
    let WorkerOutcome::Timed { facts, .. } = super::super::execute(&registry, &request).unwrap()
    else {
        panic!("timed fmod");
    };
    assert_eq!(facts.output_bytes(), 8);
    assert!(facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside());
}

#[test]
fn fmod_f64_literal_reaches_the_candidate_clock() {
    let fixture = float_fixture("f64", 8);
    let request = request(&fixture);
    let literal = literal_binary_fixture(&request, request.timing().unwrap())
        .unwrap()
        .unwrap();
    let output = invoke_output(&request, &literal).unwrap();
    assert_eq!(
        output.bytes(),
        [1.5f64.to_le_bytes(), (-1.5f64).to_le_bytes()].concat()
    );

    let registry = CandidateRegistry::seed().unwrap();
    assert!(super::super::execute(&registry, &request).is_ok());
}

/// Half rows reach the intake with exact typed bytes and the candidate serves the half result:
/// the dividends `7.5` and `-7.5` over `2` leave `1.5` and `-1.5` in the half.
#[test]
fn fmod_half_literals_pass_the_intake_and_the_candidate_serves_them() {
    for (dtype, name) in [("f16", "f16"), ("bf16", "bf16")] {
        let fixture = float_fixture(name, 2);
        let request = request(&fixture);
        let literal = literal_binary_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(
            literal.encode().unwrap(),
            fixture.encode().unwrap(),
            "{dtype}"
        );

        let output = invoke_output(&request, &literal).unwrap();
        assert_eq!(output.shape(), [2], "{dtype}");

        let half = |value: f64| match dtype {
            "f16" => train_station::F16::from_f64(value).0.to_le_bytes(),
            _ => train_station::Bf16::from_f64(value).0.to_le_bytes(),
        };
        assert_eq!(output.bytes(), [half(1.5), half(-1.5)].concat(), "{dtype}");

        let registry = CandidateRegistry::seed().unwrap();
        assert!(
            super::super::execute(&registry, &request).is_ok(),
            "{dtype}"
        );
    }
}

#[test]
fn generated_fmod_requests_keep_their_frozen_path() {
    // No fixture: the intake declines, whatever the scope, tracking or operation spelling.

    for operation in ["fmod", "fmod_int"] {
        for scope in [
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            for tracking in [0, 1, 3] {
                let request = CaseRequest::new("generated", (operation, "1.0.0"), (vec![], vec![]))
                    .with_timing(
                        TimingTicket::new(scope, 2, 1)
                            .with_tracking(tracking)
                            .with_shape((1, [8, 1, 1]), (1, [8, 1, 1])),
                    );
                assert!(
                    literal_binary_fixture(&request, request.timing().unwrap())
                        .unwrap()
                        .is_none(),
                    "{operation} {scope:?} {tracking}"
                );
            }
        }
    }

    // A fixture on another operation never becomes a fmod literal.
    let fixture = float_fixture("f32", 4);

    for operation in ["fmod_int", "add_f64", "mul_int"] {
        let request = comparison_request(operation, &fixture);
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap())
                .unwrap()
                .is_none(),
            "{operation}"
        );
    }
}

#[test]
fn fmod_literal_rejects_malformed_and_unsupported_clock_requests() {
    let fixture = float_fixture("f32", 4);
    let valid = request(&fixture);
    let valid_ticket = valid.timing().unwrap();
    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        valid.clone().with_force_path("fmod_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(valid_ticket.with_tracking(1)),
        valid.clone().with_timing(valid_ticket.with_tracking(3)),
        valid.clone().with_timing(valid_ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(valid_ticket.with_pattern(TimingPattern::Transposed)),
        valid
            .clone()
            .with_timing(valid_ticket.with_shape((1, [3, 1, 1]), (1, [1, 1, 1]))),
        CaseRequest::new(
            "version",
            ("fmod", "2.0.0"),
            (vec![], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
        CaseRequest::new(
            "attrs",
            ("fmod", "1.0.0"),
            (vec![1], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
    ];

    // Only repeated warm forward and the tracked forward and backward clocks exist: an
    // untracked forward and backward, the backward-only, retained and cold clocks are refused.
    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        bad.push(
            valid.clone().with_timing(
                TimingTicket::new(scope, 1, 1)
                    .with_tracking(0)
                    .with_shape((1, [2, 1, 1]), (1, [1, 1, 1])),
            ),
        );
    }

    for count in [1, 3] {
        let bases = (0..count)
            .map(|i| StorageBase::typed(format!("b{i}"), "f32", (vec![1], vec![0; 4])))
            .collect();
        let tensors = (0..count)
            .map(|i| contiguous(format!("t{i}"), format!("b{i}"), (&[1], 4)))
            .collect();
        bad.push(
            CaseRequest::new(
                "bad-count",
                ("fmod", "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_timing(ticket(&float_fixture("f32", 4))),
        );
    }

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
fn fmod_receipts_reject_missing_work_fence_and_reused_ready() {
    let request = request(&float_fixture("f32", 4));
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
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_retirement_is_gated_on_the_literal_row_not_the_recipe() {
    let ticket = |scope| {
        TimingTicket::new(scope, 1, 1)
            .with_tracking(0)
            .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]))
    };

    // A literal fmod row retires its output inside the clock.

    let literal = request(&float_fixture("f32", 4));
    let (fixture, completed) =
        super::super::native_fixture(&literal, literal.timing().unwrap()).unwrap();
    assert!(fixture.is_some() && completed);

    // Generated `fmod` and `fmod_int` share the recipe and keep their clock.
    for operation in ["fmod", "fmod_int"] {
        for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
            let generated = CaseRequest::new("generated", (operation, "1.0.0"), (vec![], vec![]))
                .with_timing(ticket(scope).with_tracking(3));
            let (fixture, completed) =
                super::super::native_fixture(&generated, generated.timing().unwrap()).unwrap();
            assert!(fixture.is_none() && !completed, "{operation} {scope:?}");
        }
    }

    // The six comparisons and `div_trunc` retire per recipe, not per this row fact.
    let eq = comparison_request("eq", &float_fixture("f32", 4));
    assert!(
        super::super::native_fixture(&eq, eq.timing().unwrap())
            .unwrap()
            .0
            .is_some()
    );
    assert!(
        !super::super::native_fixture(&eq, eq.timing().unwrap())
            .unwrap()
            .1
    );
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn fmod_native_literal_timing_retires_every_dtype_inside_the_clock() {
    for (dtype, width) in [("f32", 4), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        let request = request(&float_fixture(dtype, width));

        let outcome =
            crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
                .unwrap();

        let WorkerOutcome::Outputs(outputs) = outcome else {
            panic!("native output {dtype}");
        };
        assert_eq!(outputs[0].bytes().len(), 2 * width, "{dtype}");

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("native fmod {dtype}");
        };
        assert_eq!(facts.output_bytes(), 2 * width as u64, "{dtype}");
        assert!(facts.fence_observed(), "{dtype}");

        let timing = request
            .timing()
            .unwrap()
            .with_mutant(TimingMutant::SkipWork);
        let faulty = request.with_timing(timing);
        assert!(
            crate::worker::probe_native_timed(&faulty).is_err(),
            "{dtype}"
        );
    }
}
