use std::collections::HashSet;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::correctness::arange_typed::Expected;
use crate::correctness::linspace_typed::extended::{Scenario, cases, ledger_rows, scenarios};
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, WorkerOutcome};

fn actual(scenario: Scenario) -> WorkerOutcome {
    match scenario.candidate() {
        Ok(outputs) => crate::worker::process::encode_outputs(&outputs).unwrap(),
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().into(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

#[test]
fn integral_and_complex_linspace_cells_have_unique_seeds_and_independent_exact_oracles() {
    let scenarios = scenarios();
    let rows = ledger_rows();
    let cases = cases();

    assert_eq!(scenarios.len(), 70);
    assert_eq!(rows.len(), 70);
    assert_eq!(cases.len(), 70);

    let ids: HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), 70);

    for ((scenario, row), case) in scenarios.iter().zip(&rows).zip(&cases) {
        assert_eq!(Scenario::decode(&case.attributes).unwrap(), *scenario);
        assert_eq!(case.obligation_ids, [row.id()]);
        assert!(scenario.judge(&actual(*scenario)), "{}", scenario.name());
        assert_eq!(case.contract.derivative_order_value(), 0);
    }
}

#[test]
fn extended_linspace_registry_reaches_each_new_dtype_and_rejects_corrupted_wire_codes() {
    let registry = CandidateRegistry::seed().unwrap();

    for scenario in scenarios()
        .into_iter()
        .filter(|scenario| scenario.words.0[0] <= 257)
    {
        let request = scenario.request("linspace-extended-registry").unwrap();
        let outcome = match registry.invoke(CandidateCall {
            name: "linspace",
            version: request.semantic_version(),
            attributes: request.attributes(),
            inputs: &[],
        }) {
            Ok(outputs) => crate::worker::process::encode_outputs(&outputs).unwrap(),
            Err(error) => WorkerOutcome::Failure {
                kind: error.kind(),
                message: error.message().into(),
                operation_kind: error.operation_kind(),
                mutation_atomic: error.mutation_atomic(),
            },
        };
        assert!(scenario.judge(&outcome), "{}", scenario.name());
    }

    let mut words = scenarios()[0].words;
    for code in [0, 1, 2, 8, 10, 11, 12, 13, u64::MAX] {
        words.0[5] = code;
        assert!(Scenario::decode(&words.encode()).is_err());
    }
}

#[test]
fn extended_linspace_oracle_rejects_value_width_and_shape_faults() {
    for scenario in scenarios() {
        let Expected::Values { count, bytes } = scenario.expected().unwrap() else {
            continue;
        };
        assert!(
            scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                vec![count as u64],
                bytes.clone()
            )]))
        );
        assert!(
            !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                vec![1, count as u64],
                bytes.clone()
            )]))
        );

        if count == 0 {
            continue;
        }
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert!(
            !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                vec![count as u64],
                wrong
            )]))
        );
        assert!(
            !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                vec![count as u64],
                bytes[..bytes.len() - 1].to_vec()
            )]))
        );
    }
}

#[test]
fn extended_linspace_output_bytes_are_invariant_across_forced_worker_teams() {
    for mut scenario in scenarios()
        .into_iter()
        .filter(|scenario| scenario.words.0[0] == 65_537)
    {
        // Even one-byte outputs must issue at least 64 KiB per worker to admit a team.
        scenario.words.0[0] = 131_073;
        for workers in [1, 2] {
            if workers == 2 && !cfg!(feature = "parallel") {
                continue;
            }

            let runtime = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                .dispatch_trace_limit(4)
                .dispatch_mode(DispatchMode::force_schedule(
                    ("linspace_cpu", "1.0.0"),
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

            let actual = runtime.enter(|| actual(scenario));
            assert!(
                scenario.judge(&actual),
                "{} workers={workers}",
                scenario.name()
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
fn extended_linspace_native_overload_matches_the_exact_fixtures_and_output_dtypes() {
    for scenario in scenarios() {
        let native = crate::worker::probe_native_case(
            &scenario.request("extended-linspace-native").unwrap(),
            crate::worker::ProtocolLimits::default(),
        )
        .unwrap_or_else(|error| WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().into(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        });
        assert!(scenario.judge(&native), "{}: {native:?}", scenario.name());
    }
}
