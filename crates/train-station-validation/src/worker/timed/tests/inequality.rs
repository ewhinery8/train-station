//! Exact `ne`, `lt`, `le`, `gt` and `ge` intake, completion and refusal checks for the detached comparison timing scope.

use super::super::{Call, CandidateRegistry, literal_binary_fixture, materialize_call};
use crate::correctness::half_equality::{Comparison, matches, scenarios_for};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous, ordered_controls};
use crate::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingMutant, TimingPattern, TimingScope, TimingTicket,
    WorkerOutcome,
};
use crate::{Fixture, StorageBase};

/// The comparisons covered here: `ne`, `lt`, `le`, `gt` and `ge`
/// are served for common halves by the core capability.
const COMPARISONS: [(Comparison, &str); 5] = [
    (Comparison::Ne, "ne"),
    (Comparison::Lt, "lt"),
    (Comparison::Le, "le"),
    (Comparison::Gt, "gt"),
    (Comparison::Ge, "ge"),
];

/// The operand-ordered wide controls: `ne`, `le` and `gt` use the shared pairing (the strictly
/// larger operand is on the left of the second element) and `lt` and `ge` swap the sides so the
/// strictly smaller operand is on the left.
fn comparison_controls(operation: &str) -> Vec<Fixture> {
    ordered_controls(matches!(operation, "lt" | "ge"))
}

/// The exact Bool result of the two-element wide controls: `ne`, `lt` and `gt` are false then true
/// (`gt` because the second left element is strictly larger, `lt` because it is smaller after the
/// swap), while `le` and `ge` are true then false (`le` because its second left element is
/// strictly larger, `ge` because it is strictly smaller after the swap). An F32-rounded clock would
/// make the second element equal and give `[1, 1]` for `ge`.
fn control_bytes(operation: &str) -> [u8; 2] {
    if matches!(operation, "le" | "ge") {
        [1, 0]
    } else {
        [0, 1]
    }
}

/// Every exact `ne` fixture reaches the clock with its typed bytes and layout, and the candidate
/// accepts every one of them, the common-half calls included.
#[test]
fn half_inequality_exact_intake_snapshot_and_candidate_pins() {
    // 280 fixtures minus two rank-9 rows outside the ticket grammar.
    assert_eq!(exact_intake(Comparison::Ne, "ne"), 278);
}

/// Every exact `lt` fixture reaches the clock with its typed bytes and layout, and the candidate
/// accepts every one of them, the common-half calls included.
#[test]
fn half_less_exact_intake_snapshot_and_candidate_pins() {
    // 280 fixtures minus two rank-9 rows outside the ticket grammar.
    assert_eq!(exact_intake(Comparison::Lt, "lt"), 278);
}

/// Every exact `le` fixture reaches the clock with its typed bytes and layout, and the candidate
/// accepts every one of them, the common-half calls included.
#[test]
fn half_less_equal_exact_intake_snapshot_and_candidate_pins() {
    // 280 fixtures minus two rank-9 rows outside the ticket grammar.
    assert_eq!(exact_intake(Comparison::Le, "le"), 278);
}

/// Every exact `gt` fixture reaches the clock with its typed bytes and layout, and the candidate
/// accepts every one of them, the common-half calls included.
#[test]
fn half_greater_exact_intake_snapshot_and_candidate_pins() {
    // 280 fixtures minus two rank-9 rows outside the ticket grammar.
    assert_eq!(exact_intake(Comparison::Gt, "gt"), 278);
}

/// Every exact `ge` fixture reaches the clock with its typed bytes and layout, and the candidate
/// accepts every one of them, the common-half calls included.
#[test]
fn half_greater_equal_exact_intake_snapshot_and_candidate_pins() {
    // 280 fixtures minus two rank-9 rows outside the ticket grammar.
    assert_eq!(exact_intake(Comparison::Ge, "ge"), 278);
}

#[allow(clippy::print_stdout)]
fn exact_intake(comparison: Comparison, operation: &'static str) -> usize {
    let registry = CandidateRegistry::seed().unwrap();

    let runtime = super::super::runtime_for(1).unwrap();
    let mut accepted = 0;

    for row in scenarios_for(comparison) {
        if row
            .fixture
            .tensors()
            .iter()
            .any(|input| input.shape().len() > 3)
        {
            continue;
        }

        let request = comparison_request(operation, &row.fixture);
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

            let hold = super::super::setup_hold(call, request.timing().unwrap()).unwrap();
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
                matches(row.accepted(), outputs[0].dtype().name(), &actual),
                "{} prepared",
                row.name
            );

            let WorkerOutcome::Timed { facts, .. } =
                super::super::execute(&registry, &request).unwrap()
            else {
                panic!("timed {operation}");
            };
            assert_eq!(facts.output_bytes(), row.mathematical.bytes().len() as u64);
            assert!(
                facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside()
            );
            accepted += 1;
        });
    }

    println!("{operation}_timing_intake\taccepted={accepted}");
    accepted
}

#[test]
fn half_inequality_wide_literal_controls_cannot_round_through_f32() {
    for (_, operation) in COMPARISONS {
        wide_literal_controls(operation);
    }
}

fn wide_literal_controls(operation: &'static str) {
    let registry = CandidateRegistry::seed().unwrap();
    for fixture in comparison_controls(operation) {
        let request = comparison_request(operation, &fixture);
        let literal = literal_binary_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();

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
            control_bytes(operation).map(train_station::Bool)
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
fn half_inequality_rejects_malformed_and_unsupported_clock_requests() {
    for (_, operation) in COMPARISONS {
        rejects_malformed_and_unsupported(operation);
    }
}

fn rejects_malformed_and_unsupported(operation: &'static str) {
    let fixture = comparison_controls(operation).remove(0);
    let valid = comparison_request(operation, &fixture);
    let valid_ticket = valid.timing().unwrap();

    let mut bad = vec![
        valid.clone().with_run_kind(RunKind::Vjp),
        valid
            .clone()
            .with_seed(EncodedTensor::new(vec![2], vec![1, 0])),
        valid
            .clone()
            .with_force_path(format!("{operation}_cpu_scalar"), "1.0.0"),
        valid.clone().with_timing(valid_ticket.with_tracking(1)),
        valid.clone().with_timing(valid_ticket.with_owners(2)),
        valid
            .clone()
            .with_timing(valid_ticket.with_pattern(TimingPattern::Transposed)),
        valid
            .clone()
            .with_timing(valid_ticket.with_shape((1, [3, 1, 1]), (1, [2, 1, 1]))),
        CaseRequest::new("missing", (operation, "1.0.0"), (vec![], vec![]))
            .with_timing(valid_ticket),
        CaseRequest::new(
            "version",
            (operation, "2.0.0"),
            (vec![], fixture.encode().unwrap()),
        )
        .with_timing(valid_ticket),
        CaseRequest::new(
            "attrs",
            (operation, "1.0.0"),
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
                (operation, "1.0.0"),
                (vec![], Fixture::new(bases, tensors).encode().unwrap()),
            )
            .with_timing(valid_ticket),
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
fn half_inequality_receipts_reject_missing_work_fence_and_retained_output() {
    for (comparison, operation) in COMPARISONS {
        receipts_reject_faults(comparison, operation);
    }
}

fn receipts_reject_faults(comparison: Comparison, operation: &'static str) {
    let fixture = comparison_controls(operation).remove(0);
    let request = comparison_request(operation, &fixture);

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
    }

    let runtime = super::super::runtime_for(1).unwrap();
    runtime.enter(|| {
        let inputs = fixture.import().unwrap();
        let baseline = runtime.memory_stats().requested_live_bytes();

        let output = match comparison {
            Comparison::Lt => inputs[0].lt(&inputs[1]),
            Comparison::Le => inputs[0].le(&inputs[1]),
            Comparison::Gt => inputs[0].gt(&inputs[1]),
            Comparison::Ge => inputs[0].ge(&inputs[1]),
            _ => inputs[0].ne(&inputs[1]),
        }
        .unwrap();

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
fn half_inequality_native_literal_timing_and_exact_controls() {
    for (comparison, operation) in COMPARISONS {
        native_literal_timing_and_exact_controls(comparison, operation);
    }
}

#[cfg(feature = "libtorch-reference")]
fn native_literal_timing_and_exact_controls(comparison: Comparison, operation: &'static str) {
    for fixture in comparison_controls(operation) {
        let request = comparison_request(operation, &fixture);
        let output =
            crate::worker::native::run_seed_case(&request, crate::worker::ProtocolLimits::DEFAULT)
                .unwrap();
        let WorkerOutcome::Outputs(outputs) = output else {
            panic!("native exact output");
        };
        assert_eq!(outputs[0].bytes(), control_bytes(operation));
        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("native {operation}");
        };
        assert_eq!(facts.output_bytes(), 2);
        assert!(facts.fence_observed());
    }

    for row in scenarios_for(comparison)
        .into_iter()
        .filter(|row| row.name.contains("ieee_tail17") || row.name.contains("layout"))
    {
        let request = comparison_request(operation, &row.fixture);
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
            panic!("native {operation}");
        };

        assert_eq!(
            facts.output_bytes(),
            row.native.unwrap().bytes().len() as u64
        );
    }
}
