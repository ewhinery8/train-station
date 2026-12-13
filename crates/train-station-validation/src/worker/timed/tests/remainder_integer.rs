//! Exact intake, per-row literal identity, refusals and the matched native clock of the detached
//! integer `remainder` literal rows. The candidate times them since the core integer capability;
//! the native side times the completed forward work. Zero-divisor requests are
//! never rows, and the native reference refuses them before any clock starts.

use super::super::{CandidateRegistry, literal_binary_fixture};
use crate::worker::timed::tests::test_support::{comparison_request, contiguous};
use crate::worker::{CaseRequest, TimingScope};
use crate::{Fixture, StorageBase};

/// The five dtypes native `at::remainder` answers, with their element widths.
const DTYPES: [(&str, usize); 5] = [("i8", 1), ("u8", 1), ("i16", 2), ("i32", 4), ("i64", 8)];

fn bytes(value: i64, width: usize) -> Vec<u8> {
    value.to_le_bytes()[..width].to_vec()
}

/// Dividends `7` and `9` over the single divisor `4`: floor remainders `3` and `1`.
fn fixture((dtype, width): (&str, usize), dividends: &[i64], divisor: i64) -> Fixture {
    Fixture::new(
        vec![
            StorageBase::typed(
                "left",
                dtype,
                (
                    vec![dividends.len()],
                    dividends
                        .iter()
                        .flat_map(|&value| bytes(value, width))
                        .collect(),
                ),
            ),
            StorageBase::typed("right", dtype, (vec![1], bytes(divisor, width))),
        ],
        vec![
            contiguous("left", "left", (&[dividends.len()], width as isize)),
            contiguous("right", "right", (&[1], width as isize)),
        ],
    )
}

fn request(dtype: (&str, usize)) -> CaseRequest {
    comparison_request("remainder", &fixture(dtype, &[7, 9], 4))
}

#[test]
fn integer_remainder_literals_reach_the_clock_with_their_typed_bytes() {
    for dtype in DTYPES {
        let operands = fixture(dtype, &[7, 9], 4);
        let forward = request(dtype);
        let ticket = forward.timing().unwrap();

        let literal = literal_binary_fixture(&forward, ticket)
            .unwrap()
            .unwrap_or_else(|| panic!("{} literal", dtype.0));
        assert_eq!(literal.encode().unwrap(), operands.encode().unwrap());

        let (snapshot, seed) = super::super::fixture_snapshot(&forward, false).unwrap();
        assert!(seed.is_none(), "{}", dtype.0);
        assert_eq!(snapshot.encode().unwrap(), forward.fixture(), "{}", dtype.0);

        assert!(
            super::super::fixture_snapshot(&forward, true).is_err(),
            "{}",
            dtype.0
        );
    }
}

/// An integer operand has no gradient: every tracked clock is refused at the intake, on the
/// candidate and (with the reference feature) on the native side, whatever the dtype.
#[test]
fn integer_remainder_refuses_every_tracked_clock_and_the_candidate_times_the_row() {
    let registry = CandidateRegistry::seed().unwrap();
    for dtype in DTYPES {
        let forward = request(dtype);

        for tracking in 1..=3 {
            let tracked = crate::worker::timed::tests::remainder::tracked(&forward, tracking);
            assert!(
                literal_binary_fixture(&tracked, tracked.timing().unwrap()).is_err(),
                "{} {tracking}",
                dtype.0
            );
            assert!(super::super::execute(&registry, &tracked).is_err());
            #[cfg(feature = "libtorch-reference")]
            assert!(crate::worker::probe_native_timed(&tracked).is_err());
        }

        // The intake accepts the forward row and the candidate times it.
        assert!(
            literal_binary_fixture(&forward, forward.timing().unwrap())
                .unwrap()
                .is_some()
        );
        super::super::execute(&registry, &forward)
            .unwrap_or_else(|error| panic!("{}: {error}", dtype.0));
        // The scopes without a literal form stay refused.
        for scope in [
            TimingScope::BackwardOnly,
            TimingScope::RetainedBackward,
            TimingScope::ForwardCold,
        ] {
            let wrong = crate::worker::timed::tests::remainder::backward(&forward, scope, 0);
            assert!(
                literal_binary_fixture(&wrong, wrong.timing().unwrap()).is_err(),
                "{} {scope:?}",
                dtype.0
            );
        }
    }
}

/// The integer truncating control keeps its identity beside the new rows: its generated name
/// is not a literal row, and a fixture on it never becomes a `remainder` literal.
#[test]
fn the_integer_control_names_keep_their_identity() {
    for operation in ["fmod_int", "remainder_int", "div_trunc_int"] {
        assert!(!crate::worker::is_literal_binary_row(operation, true));
        assert!(!crate::worker::is_literal_binary_row(operation, false));

        let request = comparison_request(operation, &fixture(DTYPES[3], &[7, 9], 4));
        assert!(
            literal_binary_fixture(&request, request.timing().unwrap())
                .unwrap()
                .is_none(),
            "{operation}"
        );
    }

    // `fmod` with an integer fixture is a literal row of the unchanged control.
    assert!(crate::worker::is_literal_binary_row("fmod", true));
}

/// Every integer row, timed to completion through the candidate registry, retains no live or
/// reserved backing after the hold drops, under the one- and four-worker budgets.
#[test]
#[allow(clippy::print_stdout)]
fn integer_remainder_rows_retain_no_live_or_reserved_backing_at_one_and_four_workers() {
    let registry = CandidateRegistry::seed().unwrap();
    for workers in [1, 4] {
        let runtime = super::super::runtime_for(workers).unwrap();
        let (mut maximum, mut rows) = (0, 0);

        runtime.enter(|| {
            for request in crate::benchmark::remainder_integer_literal_requests(2, 1) {
                let ticket = request.timing().unwrap();
                let literal = literal_binary_fixture(&request, ticket).unwrap().unwrap();

                let call = super::super::Call {
                    registry: &registry,
                    request: &request,
                    runtime: &runtime,
                    operands: &[],
                    literal: Some(&literal),
                };

                let mut hold = super::super::setup_hold(call, ticket).unwrap();
                let iteration = super::super::work(call, ticket, (&mut hold, None)).unwrap();
                super::super::finish(crate::worker::TimingMutant::None, iteration).unwrap();
                drop(hold);

                let stats = runtime.memory_stats();
                assert_eq!(stats.requested_live_bytes(), 0, "{}", request.case_id());
                assert_eq!(stats.backing_charge(), stats.installed_backing());
                maximum = maximum.max(stats.backing_charge());
                assert!(maximum < 64 * 1024 * 1024, "bounded backing");
                rows += 1;
            }
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(rows, 160);
        println!(
            "remainder_int_backing\tbudget={workers}\trows={rows}\tmax={maximum}\tlive=0\treserved=0\ttrim=0"
        );
    }
}

#[cfg(feature = "libtorch-reference")]
mod native {
    use super::{DTYPES, fixture, request};
    use crate::worker::{TimingMutant, TimingScope, TimingTicket, WorkerOutcome};

    /// The native clock retires the completed forward output in the operand dtype, for every
    /// width and worker count, and a skipped-work fault is rejected.
    #[test]
    fn native_integer_remainder_retires_the_output_inside_the_clock() {
        for dtype in DTYPES {
            for workers in [1, 4] {
                let timing = TimingTicket::new(TimingScope::ForwardWarm, 3, workers)
                    .with_warmup(1)
                    .with_tracking(0)
                    .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]));

                let request = request(dtype).with_timing(timing);

                let WorkerOutcome::Timed { facts, .. } =
                    crate::worker::probe_native_timed(&request).unwrap()
                else {
                    panic!("native integer {}", dtype.0);
                };

                let label = format!("{} {workers}", dtype.0);
                assert_eq!(facts.output_bytes(), 2 * dtype.1 as u64, "{label}");
                assert!(facts.fence_observed(), "{label}");

                let faulty = request.with_timing(timing.with_mutant(TimingMutant::SkipWork));
                assert!(
                    crate::worker::probe_native_timed(&faulty).is_err(),
                    "{label}"
                );
            }
        }
    }

    /// A zero integer divisor is a failing request, never a timed row: native `at::remainder`
    /// raises it before any clock starts.
    #[test]
    fn native_integer_remainder_refuses_a_zero_divisor() {
        for dtype in DTYPES {
            for dividends in [&[7i64, 9][..], &[0, 0]] {
                let request = super::super::test_support::comparison_request(
                    "remainder",
                    &fixture(dtype, dividends, 0),
                );
                assert!(
                    crate::worker::probe_native_timed(&request).is_err(),
                    "{}",
                    dtype.0
                );
            }
        }
    }

    /// The dtypes without a native kernel (Bool, `u16`, `u32`, `u64`) are refused, which is why
    /// they have no row.
    #[test]
    fn native_integer_remainder_refuses_the_dtypes_without_a_kernel() {
        for dtype in [("u16", 2), ("u32", 4), ("u64", 8)] {
            let request = request(dtype);
            assert!(
                crate::worker::probe_native_timed(&request).is_err(),
                "{}",
                dtype.0
            );
        }
    }
}
