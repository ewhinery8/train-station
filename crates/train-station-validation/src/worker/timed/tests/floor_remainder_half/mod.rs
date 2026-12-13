//! Half `remainder` forward literal intake, the candidate state of each row and the native clock.
//!
//! The existing name-based literal admission lists `remainder`, and a fixture-carrying row is a
//! completed native row, so the 720 forward rows need no worker change: this file observes that
//! they admit, that the native clock reports the census's exact completed bytes at the result
//! dtype (half, F32 or F64) and that every fault and unsupported clock is refused. The candidate
//! produces every row's result dtype (it once refused the half-result rows).
//! Backward publication has its own file.

use super::super::{CandidateRegistry, literal_binary_fixture};
use crate::benchmark::{floor_remainder_half_facts, floor_remainder_half_literal_requests};
use crate::correctness::half_floor_remainder::pin::Candidate;
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};

const FORWARD_ROWS: usize = 720;
const HALF_RESULT_ROWS: usize = 408;

fn forward_requests() -> Vec<CaseRequest> {
    floor_remainder_half_literal_requests(1, 0)
        .into_iter()
        .filter(|request| {
            request
                .timing()
                .is_some_and(|ticket| ticket.tracking() == 0)
        })
        .collect()
}

#[test]
fn half_remainder_forward_rows_admit_through_the_literal_gate_as_completed_rows() {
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
fn half_remainder_candidate_state_of_each_forward_row_matches_the_census() {
    let registry = CandidateRegistry::seed().unwrap();
    let requests = forward_requests();
    let facts = floor_remainder_half_facts(&requests).unwrap();

    let mut produced = 0;
    for (request, facts) in requests.iter().zip(&facts) {
        let ticket = request.timing().unwrap();
        literal_binary_fixture(request, ticket).unwrap().unwrap();

        let outcome = super::super::execute(&registry, request);
        // The candidate produces the result dtype of every row.
        assert_eq!(
            facts.candidate(),
            &Candidate::Produced(facts.result_dtype().to_string()),
            "{}",
            request.case_id()
        );
        assert!(outcome.is_ok(), "{}", request.case_id());

        produced += 1;
    }
    assert_eq!(produced, FORWARD_ROWS);
}

#[test]
fn half_remainder_forward_refuses_patterns_and_scopes_without_a_literal_form() {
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

/// The result width a wrong default would give a half-result row: four bytes per element.
fn four_byte_output(census_bytes: u64, result: &str) -> u64 {
    census_bytes / FixtureDtype::named(result).unwrap().width as u64 * 4
}

#[test]
fn half_remainder_wrong_width_expectations_are_distinguished_from_the_census() {
    let requests = forward_requests();
    let facts = floor_remainder_half_facts(&requests).unwrap();
    let (mut half, mut wide) = (0, 0);

    for facts in &facts {
        let four = four_byte_output(facts.output_bytes(), facts.result_dtype());
        if matches!(facts.result_dtype(), "f16" | "bf16") {
            assert_ne!(four, facts.output_bytes());
            half += 1;
        } else if facts.result_dtype() == "f32" {
            assert_eq!(four, facts.output_bytes());
            wide += 1;
        }
    }
    assert_eq!(half, HALF_RESULT_ROWS);
    assert!(wide > 0);
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_remainder_native_forward_clock_reports_exact_completed_bytes_and_rejects_faults() {
    use crate::worker::{TimingMutant, WorkerOutcome};

    let requests = forward_requests();
    let facts = floor_remainder_half_facts(&requests).unwrap();
    let mut checked = 0;
    for (request, facts) in requests.iter().zip(&facts) {
        let ticket = request.timing().unwrap();

        let WorkerOutcome::Timed { facts: timed, .. } =
            crate::worker::probe_native_timed(request).unwrap()
        else {
            panic!("{} native clock", request.case_id());
        };
        assert_eq!(
            timed.output_bytes(),
            facts.output_bytes(),
            "{}",
            request.case_id()
        );
        assert!(timed.fence_observed(), "{}", request.case_id());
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

#[cfg(feature = "libtorch-reference")]
mod backward;
