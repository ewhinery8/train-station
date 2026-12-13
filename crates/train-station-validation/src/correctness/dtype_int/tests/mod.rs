//! Tests of the integer dtype matrix: seeds against ledger rows, the library against the exact
//! oracle, and forced schedules.

pub(super) mod bf16_float_tests;
pub(super) mod bf16_source_tests;
pub(super) mod c64_source_faults;
pub(super) mod c64_source_tests;
pub(super) mod extrema_tests;
pub(crate) mod floor_remainder;
pub(super) mod fmod;

use std::collections::HashSet;

use train_station::Tensor;
use train_station::kernel::DispatchMode;

use super::*;
use crate::correctness::CheckStatus;
use crate::correctness::tests::{assert_cases_match_rows, rows_of};
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, ProtocolLimits};

/// A scenario cannot be tested without being required, or required without being tested. The
/// typed F32-source cast gradient rows (order 1) belong to `cast_int` and ship their own cases;
/// the F16, BF16, C64 and C128 materializer rows (both orders) belong to `copy_host` the same way.
#[test]
fn seed_cases_and_ledger_rows_are_the_same_set() {
    let ledger = crate::correctness::shipping_ledger();
    for family in FAMILIES {
        let required = rows_of(&ledger, family, None);
        let mut cases = family_cases(family).unwrap();
        if *family == "cast_int" {
            cases.extend(crate::correctness::cast_gradient_typed::cases());
        }
        if *family == "copy_host" {
            cases.extend(crate::correctness::dtype_half::copy_host_cases());
            cases.extend(crate::correctness::dtype_complex::cases(family).unwrap());
        }

        assert_cases_match_rows(family, &required, &cases);
    }
}

#[test]
fn scenario_identities_are_unique_per_family() {
    for family in FAMILIES {
        let mut seen = HashSet::new();
        for scenario in scenarios(family) {
            assert!(
                seen.insert(scenario.name.clone()),
                "duplicate {family} {} ({})",
                scenario.name,
                scenario.dtype
            );
        }
    }
}

pub(super) fn run(case: &crate::correctness::SeedCase) -> Result<Vec<u8>, crate::ValidationError> {
    let imported = case.fixture.import_tracked(ProtocolLimits::DEFAULT)?;
    let outputs = CandidateRegistry::seed()?.invoke(CandidateCall {
        name: case.contract.name(),
        version: case.contract.semantic_version(),
        attributes: &case.attributes,
        inputs: &imported.inputs,
    })?;
    // A content-fallible failure surfaces when the output is realized.
    encode_tensor_bytes(&outputs[0])
}

pub(super) fn failing_index(message: &str) -> Option<usize> {
    let rest = &message[message.rfind("index ")? + "index ".len()..];
    rest.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

/// The library satisfies the independent exact oracle on every scenario (default dispatch, in
/// process); the worker runs add LibTorch, every kernel path and the forced schedules.
#[test]
fn the_library_satisfies_the_exact_oracle_on_every_scenario() {
    for family in FAMILIES {
        for case in family_cases(family)
            .unwrap()
            .into_iter()
            .filter(|case| case.derivative_order == 0)
        {
            let expect = expected(&case).expect("every case has an expectation");

            match (run(&case), expect) {
                (Ok(bytes), Expect::Value { shape, bytes: want }) => {
                    // A NaN agrees with any NaN of the same component: its payload is no
                    // part of a conversion's contract.
                    let agrees = if case.family == "logsumexp_int" {
                        // Promoted reductions use their declared bound-ratio oracle, while
                        // exact integer operations below keep their byte assertions.
                        logsumexp::accuracy(
                            &case,
                            &crate::worker::EncodedTensor::new(
                                shape.into_iter().map(|extent| extent as u64).collect(),
                                bytes.clone(),
                            ),
                        )
                        .0 == CheckStatus::Pass
                    } else if promoted::base(&case.family).is_some() {
                        let shape = case.fixture.import().unwrap()[0]
                            .shape()
                            .iter()
                            .map(|&extent| extent as u64)
                            .collect();
                        promoted::accuracy(
                            &case,
                            &crate::worker::EncodedTensor::new(shape, bytes.clone()),
                        )
                        .0 == CheckStatus::Pass
                    } else {
                        match nan_rule(&case) {
                            Some(floats) => floats.first_disagreement(&bytes, &want).is_none(),
                            None => bytes == want,
                        }
                    };
                    assert!(agrees, "{}: {bytes:?} where {want:?}", case.case_id);
                }
                (Err(error), Expect::Error { kind, index }) => {
                    assert_eq!(
                        error.operation_kind(),
                        Some(kind),
                        "{}: {}",
                        case.case_id,
                        error.message()
                    );
                    if let Some(want) = index {
                        assert_eq!(
                            failing_index(error.message()),
                            Some(want),
                            "{}",
                            case.case_id
                        );
                    }
                }
                (outcome, expect) => {
                    panic!(
                        "{}: {:?} where {:?} is expected",
                        case.case_id,
                        outcome.map(|bytes| bytes.len()),
                        expect
                    )
                }
            }
        }
    }
}

/// Every scenario flagged for invariance runs on each forced schedule bit for bit, and a
/// failing one reports the same lowest index under every worker count.
#[test]
fn forced_schedules_agree_on_values_and_on_the_failing_index() {
    for case in family_cases("cast_int")
        .unwrap()
        .into_iter()
        .filter(|case| case.checks.contains(&CheckKind::CanonicalInvariance))
    {
        let expect = expected(&case).unwrap();

        for (schedule, workers) in [
            ("serial-scalar-cleanup", 1),
            ("team2-scalar-cleanup", 2),
            ("team4-scalar-cleanup", 4),
        ] {
            if workers > 1 && !cfg!(feature = "parallel") {
                continue;
            }

            let runtime = train_station::Runtime::builder()
                .install(train_station::BuiltinCpuProvider)
                .unwrap()
                .cpu_execution(
                    train_station::runtime::CpuExecutionOptions::new().with_max_workers(4),
                )
                .dispatch_mode(DispatchMode::force_schedule(
                    ("cast_cpu_portable", "1.0.0"),
                    (schedule, workers),
                ))
                .build()
                .unwrap();

            // A team is granted when the shared executor has idle workers; concurrent tests can
            // hold them, so an ineligible grant is retried until it is given (the schedule
            // always runs before this test passes).
            let mut outcome = runtime.enter(|| run(&case));
            for _ in 0..200 {
                if !outcome
                    .as_ref()
                    .is_err_and(|error| error.message().contains("ineligible"))
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
                outcome = runtime.enter(|| run(&case));
            }

            match (outcome, &expect) {
                (Ok(bytes), Expect::Value { bytes: want, .. }) => {
                    assert_eq!(&bytes, want, "{schedule}")
                }
                (Err(error), Expect::Error { index, .. }) => {
                    assert_eq!(
                        failing_index(error.message()),
                        *index,
                        "{schedule}: {}",
                        error.message()
                    );
                }
                (outcome, expect) => panic!(
                    "{schedule}: {:?} where {expect:?}",
                    outcome.map(|bytes| bytes.len())
                ),
            }
        }
    }
}

/// A tensor of the dtype imports with exactly the operand's logical elements.
#[test]
fn every_scenario_imports_with_the_declared_layout_and_elements() {
    for family in FAMILIES {
        for scenario in scenarios(family) {
            let fixture = operand::fixture(&scenario.operands).unwrap();
            let tensors = fixture.import().unwrap();

            for (operand, tensor) in scenario.operands.iter().zip(&tensors) {
                assert_eq!(
                    tensor.dtype().name(),
                    operand.dtype(),
                    "{family}/{}",
                    scenario.name
                );
                assert_eq!(
                    tensor.shape(),
                    operand.view_shape(),
                    "{family}/{}",
                    scenario.name
                );
                assert_eq!(
                    encode_tensor_bytes(tensor).unwrap(),
                    operand.logical().concat(),
                    "{family}/{}",
                    scenario.name
                );
            }
        }
    }

    let _ = Tensor::zeros(&[1]);
}

/// The registered promotion pairs and the no-rule rows are exactly the 78 unordered pairs.
#[test]
fn promotion_rows_cover_every_unordered_pair_once() {
    let rows = scenarios("promote_int");
    assert_eq!(rows.len(), 78);
    let no_rule = rows
        .iter()
        .filter(|row| row.name.starts_with("no_rule_"))
        .count();
    assert_eq!(no_rule, 5);
}
