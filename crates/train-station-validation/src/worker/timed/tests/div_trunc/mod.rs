//! Exact intake, candidate identity and refusal checks for the detached `div_trunc` timing scope.

use super::super::{Call, CandidateRegistry, literal_binary_fixture};
use crate::correctness::half_quotient::{Incumbent, matches, scenarios};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous, ticket};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, StorageBase};

fn request(fixture: &Fixture) -> CaseRequest {
    comparison_request("div_trunc", fixture)
}

/// Dividends `7.5` and `-7.5` over the single divisor `2` truncate to `3` and `-3`.
fn float_fixture() -> Fixture {
    let dividends = [7.5f32.to_le_bytes(), (-7.5f32).to_le_bytes()].concat();
    Fixture::new(
        vec![
            StorageBase::typed("left", "f32", (vec![2], dividends)),
            StorageBase::typed("right", "f32", (vec![1], 2f32.to_le_bytes().to_vec())),
        ],
        vec![
            contiguous("left", "left", (&[2], 4)),
            contiguous("right", "right", (&[1], 4)),
        ],
    )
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
fn div_trunc_literal_reaches_the_clock_with_its_typed_bytes_and_truncates() {
    let fixture = float_fixture();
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
        [3f32.to_le_bytes(), (-3f32).to_le_bytes()].concat()
    );

    let registry = CandidateRegistry::seed().unwrap();
    let WorkerOutcome::Timed { facts, .. } = super::super::execute(&registry, &request).unwrap()
    else {
        panic!("timed div_trunc");
    };
    assert_eq!(facts.output_bytes(), 8);
    assert!(facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside());
}

#[test]
fn div_trunc_integer_zero_divisor_fails_in_the_candidate_not_the_intake() {
    let fixture = Fixture::new(
        vec![
            StorageBase::typed(
                "left",
                "i32",
                (vec![2], [5i32.to_le_bytes(), 6i32.to_le_bytes()].concat()),
            ),
            StorageBase::typed("right", "i32", (vec![1], 0i32.to_le_bytes().to_vec())),
        ],
        vec![
            contiguous("left", "left", (&[2], 4)),
            contiguous("right", "right", (&[1], 4)),
        ],
    );

    let request = request(&fixture);
    let literal = literal_binary_fixture(&request, request.timing().unwrap())
        .unwrap()
        .unwrap();

    assert!(invoke_output(&request, &literal).is_err());
    assert!(super::super::execute(&CandidateRegistry::seed().unwrap(), &request).is_err());
}

/// Every exact scenario reaches the clock with its typed bytes and layout. Since the result-dtype
/// switch the mixed integer/Bool calls and the common-half calls all return the half the
/// capability computes, so this pins the candidate per scenario without crediting any half
/// timing.
#[test]
fn div_trunc_exact_intake_snapshot_and_incumbent_pins() {
    let (mut promoted, mut halves) = (0, 0);
    for row in scenarios() {
        if row
            .fixture
            .tensors()
            .iter()
            .any(|input| input.shape().len() > 3)
        {
            continue;
        }

        let request = request(&row.fixture);
        let literal = literal_binary_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();

        assert_eq!(
            literal.encode().unwrap(),
            row.fixture.encode().unwrap(),
            "{}",
            row.name
        );
        assert_eq!(
            super::super::fixture_snapshot(&request, false)
                .unwrap()
                .0
                .encode()
                .unwrap(),
            request.fixture(),
            "{}",
            row.name
        );

        match (&row.incumbent, invoke_output(&request, &literal)) {
            // The pre-switch pair promoted to F32; the switched core returns the half (one
            // rounding of each integer, the independent result), as for the refused common-half
            // pair.
            (incumbent @ (Incumbent::Float32(_) | Incumbent::Refused), Ok(actual)) => {
                assert!(
                    matches(&row.expected, row.half, row.half, &actual),
                    "{}",
                    row.name
                );
                assert!(
                    super::super::execute(&CandidateRegistry::seed().unwrap(), &request).is_ok()
                );
                if matches!(incumbent, Incumbent::Float32(_)) {
                    promoted += 1;
                } else {
                    halves += 1;
                }
            }
            _ => panic!("{} differs from its pin", row.name),
        }
    }

    // 358 scenarios minus four rank-9 cells outside the ticket grammar (two shared, two extent).
    assert_eq!((promoted, halves), (154, 200));
}

#[test]
fn div_trunc_rejects_malformed_and_unsupported_clock_requests() {
    let fixture = float_fixture();
    let valid = request(&fixture);
    let valid_ticket = valid.timing().unwrap();

    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![0; 8])),
        valid
            .clone()
            .with_force_path("div_trunc_cpu_scalar", "1.0.0"),
        valid.clone().with_timing(valid_ticket.with_tracking(1)),
        valid.clone().with_timing(valid_ticket.with_tracking(3)),
        valid.clone().with_timing(valid_ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(valid_ticket.with_pattern(TimingPattern::Transposed)),
        valid
            .clone()
            .with_timing(valid_ticket.with_shape((1, [3, 1, 1]), (1, [1, 1, 1]))),
        CaseRequest::new("missing", ("div_trunc", "1.0.0"), (vec![], vec![]))
            .with_timing(valid_ticket),
        CaseRequest::new(
            "version",
            ("div_trunc", "2.0.0"),
            (vec![], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
        CaseRequest::new(
            "attrs",
            ("div_trunc", "1.0.0"),
            (vec![1], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
    ];

    for scope in [
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
        TimingScope::ForwardCold,
    ] {
        bad.push(valid.clone().with_timing(
            TimingTicket::new(scope, 1, 1).with_shape((1, [2, 1, 1]), (1, [1, 1, 1])),
        ));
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
                ("div_trunc", "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_timing(ticket(&float_fixture())),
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

mod backward;

#[test]
fn div_trunc_receipts_reject_missing_work_fence_and_reused_ready() {
    let request = request(&float_fixture());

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

#[test]
fn unrelated_operations_keep_their_generated_fixture_path() {
    let fixture = float_fixture();
    for operation in ["div_f64", "div_trunc_int", "fmod_int", "add_int"] {
        let request = comparison_request(operation, &fixture);
        let timing = request.timing().unwrap();
        assert!(
            literal_binary_fixture(&request, timing).unwrap().is_none(),
            "{operation}"
        );
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn div_trunc_native_literal_timing_retires_the_final_output_inside_the_clock() {
    let request = request(&float_fixture());
    let outcome =
        crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
            .unwrap();
    let WorkerOutcome::Outputs(outputs) = outcome else {
        panic!("native output");
    };
    assert_eq!(
        outputs[0].bytes(),
        [3f32.to_le_bytes(), (-3f32).to_le_bytes()].concat()
    );

    let WorkerOutcome::Timed { facts, .. } = crate::worker::probe_native_timed(&request).unwrap()
    else {
        panic!("native div_trunc");
    };
    assert_eq!(facts.output_bytes(), 8);
    assert!(facts.fence_observed());

    let timing = request
        .timing()
        .unwrap()
        .with_mutant(TimingMutant::SkipWork);
    let faulty = request.with_timing(timing);
    assert!(crate::worker::probe_native_timed(&faulty).is_err());
}
