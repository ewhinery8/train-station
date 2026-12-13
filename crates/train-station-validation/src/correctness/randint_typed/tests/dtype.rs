use std::collections::HashSet;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime};

use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::Expected;
use crate::correctness::randint_typed::dtypes::{self, SampleDtype};
use crate::correctness::randint_typed::{RandintScenario, ledger_rows, seed_case};
use crate::worker::{EncodedTensor, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

fn actual(scenario: &RandintScenario) -> WorkerOutcome {
    match dtypes::candidate(scenario.wire(), &[]) {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => failure(error),
    }
}

fn failure(error: ValidationError) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: error.kind(),
        message: error.message().into(),
        operation_kind: error.operation_kind(),
        mutation_atomic: error.mutation_atomic(),
    }
}

fn payload(count: u64, bytes: Vec<u8>) -> WorkerOutcome {
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count], bytes)])
}

#[test]
fn every_integer_output_has_edge_cases_an_exact_oracle_and_unique_dtype_obligations() {
    let mut cells = HashSet::new();
    let mut names = HashSet::new();
    let rows = ledger_rows();

    for (scenario, _) in dtypes::shipped() {
        cells.insert(scenario.kind);
        assert!(names.insert(scenario.name()));
        assert_eq!(
            RandintScenario::decode(&scenario.wire().encode()).unwrap(),
            *scenario
        );
        assert!(scenario.judge(&actual(scenario)), "{}", scenario.name());

        let case = seed_case(scenario);
        let row = rows
            .iter()
            .find(|row| row.id() == case.obligation_ids[0])
            .unwrap();

        assert_eq!(row.dtype(), scenario.kind.dtype().name());
        assert_eq!(case.derivative_order, 0);

        if let Expected::Values { count, bytes } = &scenario.expected {
            let expected = payload(*count as u64, bytes.clone());
            assert!(scenario.judge_distribution(&expected));
        }
    }

    assert_eq!(cells.len(), 9);
    for kind in cells {
        assert!(
            dtypes::shipped()
                .iter()
                .filter(|(scenario, _)| scenario.kind == kind)
                .count()
                >= 3
        );
    }
}

#[test]
fn dtype_registry_routes_each_new_constructor_boundary() {
    for (scenario, _) in dtypes::shipped() {
        assert!(
            scenario.judge(&crate::correctness::randint_typed::tests::library(scenario)),
            "{}",
            scenario.name()
        );
    }
}

#[test]
fn each_integer_checker_rejects_value_width_shape_and_range_faults() {
    for (scenario, _) in dtypes::shipped()
        .iter()
        .filter(|(scenario, _)| scenario.count == 257)
    {
        let Expected::Values { count, bytes } = &scenario.expected else {
            panic!("values case")
        };

        let mut corrupt = bytes.clone();
        corrupt[0] ^= 1;

        assert!(!scenario.judge(&payload(*count as u64, corrupt)));
        assert!(!scenario.judge(&payload(*count as u64, bytes[..bytes.len() - 1].to_vec())));
        assert!(!scenario.judge(&payload(*count as u64 + 1, bytes.clone())));

        // All-one bits decode to -1 (signed) or an unsigned value beyond this range.
        // For signed ranges use the excluded high endpoint instead.
        let width = scenario.kind.dtype().element_stride();
        let mut outside = bytes.clone();
        if scenario.kind == SampleDtype::Numeric(RangeKind::I128) {
            outside[..width].copy_from_slice(&i128::MAX.to_le_bytes());
        } else if scenario.range.1 < i64::MAX {
            outside[..width].copy_from_slice(&i128::from(scenario.range.1).to_le_bytes()[..width]);
        } else {
            outside[..width].fill(0xff);
        }

        // The narrow signed full-range high wraps, so use a wrong frame width for that
        // distribution check; exact bytes still reject any wrap of the excluded endpoint.
        assert!(!scenario.judge(&payload(*count as u64, outside.clone())));

        if matches!(
            scenario.kind,
            SampleDtype::Numeric(RangeKind::I128 | RangeKind::U64 | RangeKind::U128)
        ) {
            assert!(!scenario.judge_distribution(&payload(*count as u64, outside)));
        }
    }
}

#[test]
fn dtype_words_accept_shipped_codes_and_refuse_malformed_codes() {
    for kind in RangeKind::ALL
        .into_iter()
        .map(SampleDtype::Numeric)
        .chain([SampleDtype::Bool])
    {
        let scenario = RandintScenario::with_dtype((23, 7), (0, 1), (0, kind)).unwrap();
        assert_eq!(
            RandintScenario::decode(&scenario.wire().encode()).unwrap(),
            scenario
        );
    }

    for code in [u64::from(RangeKind::I64.code()), 16, 17, 18, u64::MAX] {
        let words = ConstructionWords([0, 23, 7, 0, 1, code]);
        assert_eq!(
            RandintScenario::decode(&words.encode()).unwrap_err().kind(),
            ValidationErrorKind::Setup,
            "{code}"
        );
    }
}

#[test]
fn bool_randint_uses_canonical_bytes_and_checks_bounds_before_empty() {
    let scenario = RandintScenario::with_dtype((23, 7), (0, 2), (17, SampleDtype::Bool)).unwrap();
    assert_eq!(scenario.wire().0, [17, 23, 7, 0, 2, 2]);
    let exact = vec![0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1];
    assert!(scenario.judge(&payload(17, exact.clone())));
    assert!(
        scenario.judge(&crate::correctness::randint_typed::tests::library(
            &scenario
        ))
    );

    let mut malformed = exact;
    malformed[0] = 2;
    assert!(!scenario.judge(&payload(17, malformed.clone())));
    assert!(!scenario.judge_distribution(&payload(17, malformed)));

    for range in [(-1, 2), (0, 3)] {
        let empty = RandintScenario::with_dtype((23, 7), range, (0, SampleDtype::Bool)).unwrap();
        assert_eq!(
            empty.expected_error(),
            Some(train_station::ErrorKind::Shape)
        );
        assert!(empty.judge(&crate::correctness::randint_typed::tests::library(&empty)));
    }
}

#[test]
fn real_randint_checks_both_exact_integer_endpoints_even_when_empty() {
    for (kind, bound) in [
        (RangeKind::F16, 2048),
        (RangeKind::Bf16, 256),
        (RangeKind::F32, 16_777_216),
        (RangeKind::F64, 9_007_199_254_740_992),
    ] {
        for (value, expected_error) in [
            (-bound - 1, Some(ErrorKind::Shape)),
            (-bound, None),
            (bound, None),
            (bound + 1, Some(ErrorKind::Shape)),
        ] {
            for count in [0, 1] {
                let scenario =
                    RandintScenario::with_dtype((23, 7), (value, value + 1), (count, kind.into()))
                        .unwrap();
                assert_eq!(
                    scenario.expected_error(),
                    expected_error,
                    "{kind:?} {value}"
                );
                assert!(
                    scenario.judge(&actual(&scenario)),
                    "{kind:?} {value} {count}"
                );
            }
        }
    }
}

#[test]
fn integer_constructor_is_bitwise_invariant_across_forced_worker_counts() {
    for kind in RangeKind::ALL
        .into_iter()
        .filter(|kind| dtypes::is_integer(*kind))
    {
        let scenario =
            RandintScenario::with_dtype((23, 7), (0, 127), (262_145, kind.into())).unwrap();

        for workers in [1, 2] {
            if workers == 2 && !cfg!(feature = "parallel") {
                continue;
            }

            let runtime = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                .dispatch_trace_limit(4)
                .dispatch_mode(DispatchMode::force_schedule(
                    ("randint_cpu", "splitmix-substreams-v1"),
                    (
                        if workers == 1 {
                            "serial-scalar-cleanup"
                        } else {
                            "team2-scalar-cleanup"
                        },
                        workers,
                    ),
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            assert!(
                scenario.judge(&runtime.enter(|| actual(&scenario))),
                "{kind:?} {workers}"
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers)
            );
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn randint_libtorch_probes_cover_added_dtypes_and_128_bit_reference_gaps() {
    let mut cells = HashSet::new();

    for (scenario, class) in dtypes::shipped().iter().chain(dtypes::answered_shipped()) {
        let request = scenario.case_request("randint-dtype-probe").unwrap();
        let native =
            crate::worker::probe_native_case(&request, crate::worker::ProtocolLimits::default())
                .unwrap_or_else(failure);

        if matches!(
            scenario.kind,
            SampleDtype::Numeric(RangeKind::I128 | RangeKind::U128)
        ) {
            assert_eq!(
                *class,
                crate::correctness::arange_typed::NativeOutcome::NoAnalogue
            );
            assert!(
                matches!(&native, WorkerOutcome::Failure { message, .. } if message.contains("128-bit integers have no LibTorch scalar type")),
                "{} must remain a native gap: {native:?}",
                scenario.name()
            );
        }

        assert!(
            scenario.native_holds(*class, &native),
            "{}: {class:?} {native:?}",
            scenario.name()
        );

        cells.insert(scenario.kind);
    }

    assert_eq!(cells.len(), RangeKind::ALL.len());
}
