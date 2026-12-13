//! Half `div_floor` forward literal intake, the candidate state of each row and the native clock.
//!
//! The candidate serves every half row: a same-half pair, every mixed pair and every
//! original-scalar divisor. The native clock covers every row. Backward masks belong to the
//! backward file.

use super::super::{CandidateRegistry, literal_binary_fixture};
#[cfg(feature = "libtorch-reference")]
use crate::Fixture;
use crate::benchmark::div_floor_half_literal_requests;
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};

const FORWARD_ROWS: usize = 720;

fn forward_requests() -> Vec<CaseRequest> {
    div_floor_half_literal_requests(1, 0)
        .into_iter()
        .filter(|request| {
            request
                .timing()
                .is_some_and(|ticket| ticket.tracking() == 0)
        })
        .collect()
}

/// The promoted result dtype of two operands, each a dtype and whether it is zero-dimensional.
/// A zero-dimensional operand yields to a dimensioned one of the same or a higher category; two
/// floats of different widths take the wider, and the F16/BF16 pair takes F32.
fn promoted_dtype(operands: [(&str, bool); 2]) -> &'static str {
    let category = |dtype: &str| match dtype {
        "bool" => 0,
        "i32" => 1,
        _ => 2,
    };
    let rank = |dtype: &str| match dtype {
        "f64" => 4,
        "f32" => 3,
        "f16" | "bf16" => 2,
        "i32" => 1,
        _ => 0,
    };

    let [(left, left_zero), (right, right_zero)] = operands;
    let winner = match (left_zero, right_zero) {
        (true, false) if category(left) <= category(right) => right,
        (false, true) if category(right) <= category(left) => left,
        _ if matches!((left, right), ("f16", "bf16") | ("bf16", "f16")) => "f32",
        _ if rank(left) >= rank(right) => left,
        _ => right,
    };

    assert!(category(winner) == 2, "no floating result in {operands:?}");

    FixtureDtype::named(winner).unwrap().name
}

#[cfg(feature = "libtorch-reference")]
/// The promoted result dtype of a fixture's two operands.
fn promoted_of(fixture: &Fixture) -> &'static str {
    let shapes = [fixture.tensors()[0].shape(), fixture.tensors()[1].shape()];
    promoted_dtype([
        (fixture.bases()[0].dtype(), shapes[0].is_empty()),
        (fixture.bases()[1].dtype(), shapes[1].is_empty()),
    ])
}

#[cfg(feature = "libtorch-reference")]
/// The broadcast result shape of a fixture's two operands.
fn broadcast_shape(fixture: &Fixture) -> Vec<usize> {
    let shapes = [fixture.tensors()[0].shape(), fixture.tensors()[1].shape()];
    let rank = shapes[0].len().max(shapes[1].len());
    (0..rank)
        .map(|axis| {
            shapes
                .iter()
                .map(|shape| {
                    let missing = rank - shape.len();
                    if axis < missing {
                        1
                    } else {
                        shape[axis - missing]
                    }
                })
                .max()
                .unwrap()
        })
        .collect()
}

#[cfg(feature = "libtorch-reference")]
/// The completed forward bytes: the broadcast element count at the promoted result width.
fn expected_output_bytes(fixture: &Fixture) -> u64 {
    let width = FixtureDtype::named(promoted_of(fixture)).unwrap().width as u64;
    broadcast_shape(fixture).iter().product::<usize>() as u64 * width
}

#[test]
fn half_div_floor_forward_rows_admit_through_the_literal_gate_with_exact_bytes() {
    let requests = forward_requests();
    assert_eq!(requests.len(), FORWARD_ROWS);

    let mut names = std::collections::BTreeSet::new();
    for request in &requests {
        assert!(names.insert(request.case_id().to_owned()));

        let ticket = request.timing().unwrap();
        assert_eq!(ticket.scope(), TimingScope::ForwardWarm);
        assert!([1, 4].contains(&ticket.workers()));
        let fixture = literal_binary_fixture(request, ticket).unwrap().unwrap();
        assert_eq!(fixture.encode().unwrap(), request.fixture());
        assert!(!super::super::equality::completes_mixed_floor(
            request, &fixture
        ));
        assert!(!super::super::equality::completes_div_trunc(request));

        let imported = fixture
            .import_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
            .unwrap();

        for (tensor, description) in imported.iter().zip(fixture.tensors()) {
            assert_eq!(tensor.shape(), description.shape());
            assert_eq!(tensor.layout().byte_strides(), description.byte_strides());
        }
    }
}

#[test]
fn half_div_floor_candidate_serves_every_forward_row() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut served = 0;
    for request in forward_requests() {
        let ticket = request.timing().unwrap();
        literal_binary_fixture(&request, ticket).unwrap().unwrap();

        assert!(
            super::super::execute(&registry, &request).is_ok(),
            "{}",
            request.case_id()
        );
        served += 1;
    }

    assert_eq!(served, FORWARD_ROWS);
}

#[test]
fn half_div_floor_forward_refuses_patterns_and_scopes_without_a_literal_form() {
    let registry = CandidateRegistry::seed().unwrap();
    for request in forward_requests().into_iter().step_by(37) {
        let original = request.timing().unwrap();
        let shapes = (
            (original.rank_a(), original.dims_a()),
            (original.rank_b(), original.dims_b()),
        );

        for pattern in [
            TimingPattern::AlternatingShape,
            TimingPattern::AlternatingEqualShape,
        ] {
            let ticket = original.with_pattern(pattern);
            let bad = request.clone().with_timing(ticket);

            assert!(literal_binary_fixture(&bad, ticket).is_err());
            assert!(super::super::execute(&registry, &bad).is_err());
            #[cfg(feature = "libtorch-reference")]
            assert!(crate::worker::probe_native_timed(&bad).is_err());
        }

        for scope in [
            TimingScope::ForwardWarm,
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
            TimingScope::ProcessCold,
        ] {
            for tracking in [0, 1, 2, 3] {
                if scope == TimingScope::ForwardWarm && tracking == 0 {
                    continue;
                }

                let ticket = TimingTicket::new(scope, 1, 1)
                    .with_tracking(tracking)
                    .with_shape(shapes.0, shapes.1);

                let bad = request.clone().with_timing(ticket);
                assert!(literal_binary_fixture(&bad, ticket).is_err());
                assert!(super::super::execute(&registry, &bad).is_err());
                #[cfg(feature = "libtorch-reference")]
                assert!(crate::worker::probe_native_timed(&bad).is_err());
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_div_floor_native_forward_clock_reports_exact_completed_bytes_and_rejects_faults() {
    use crate::worker::{TimingMutant, WorkerOutcome};

    let mut checked = 0;
    for request in forward_requests() {
        let ticket = request.timing().unwrap();
        let fixture = literal_binary_fixture(&request, ticket).unwrap().unwrap();
        let expected = expected_output_bytes(&fixture);

        let WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("{} native clock", request.case_id());
        };

        assert_eq!(facts.output_bytes(), expected, "{}", request.case_id());
        assert!(facts.fence_observed(), "{}", request.case_id());
        checked += 1;

        // Candidate timing faults have no native form, so a fault never reports bytes.
        if checked % 24 == 0 {
            for mutant in [
                TimingMutant::SkipWork,
                TimingMutant::OmitFence,
                TimingMutant::ReuseReady,
                TimingMutant::MaterializeInsideTimer,
            ] {
                let faulty = request.clone().with_timing(ticket.with_mutant(mutant));
                assert!(
                    crate::worker::probe_native_timed(&faulty).is_err(),
                    "{} {mutant:?}",
                    request.case_id()
                );
            }
        }
    }

    assert_eq!(checked, FORWARD_ROWS);
}

#[test]
fn promoted_dtype_and_expected_bytes_name_each_operand_identity() {
    for (operands, promoted) in [
        ([("f16", false), ("f16", false)], "f16"),
        ([("bf16", false), ("bf16", true)], "bf16"),
        ([("f16", false), ("bf16", false)], "f32"),
        ([("bf16", false), ("f16", true)], "bf16"),
        ([("f16", false), ("f32", false)], "f32"),
        ([("f32", true), ("f16", false)], "f16"),
        ([("f16", true), ("f64", false)], "f64"),
        ([("i32", false), ("f16", true)], "f16"),
        ([("bf16", false), ("bool", false)], "bf16"),
    ] {
        assert_eq!(promoted_dtype(operands), promoted, "{operands:?}");
    }
}

#[cfg(feature = "libtorch-reference")]
mod backward;
