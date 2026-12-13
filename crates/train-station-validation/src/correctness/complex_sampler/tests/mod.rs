use std::collections::HashSet;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime};

use crate::correctness::arange_typed::Expected;
use crate::correctness::complex_sampler::{Scenario, cases, oracle, scenarios};
use crate::worker::{EncodedTensor, WorkerOutcome};

fn actual(scenario: Scenario) -> WorkerOutcome {
    crate::worker::process::encode_outputs(&scenario.candidate().unwrap()).unwrap()
}

fn expected(scenario: Scenario) -> WorkerOutcome {
    let Expected::Values { count, bytes } = oracle::expected(scenario).unwrap() else {
        panic!("value fixture");
    };
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count as u64], bytes)])
}

#[test]
fn complex_sampler_cells_have_exact_oracles_and_unique_obligations() {
    let mut ids = HashSet::new();

    for family in ["uniform", "normal"] {
        let selected = cases(family);
        assert_eq!(selected.len(), 12);

        for scenario in scenarios(family) {
            let case = scenario.case();
            assert!(ids.insert(case.obligation_ids[0].clone()));
            assert_eq!(
                Scenario::decode(family, &case.attributes).unwrap(),
                scenario
            );
            assert!(scenario.exact(&actual(scenario)), "{}", scenario.name());
            assert!(scenario.law(&expected(scenario)), "{}", scenario.name());
        }
    }

    assert_eq!(ids.len(), 24);
}

#[test]
fn complex_sampler_checkers_reject_component_value_shape_width_and_dependency_faults() {
    for family in ["uniform", "normal"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.words.0[0] == 65_537)
        {
            let Expected::Values { count, bytes } = oracle::expected(scenario).unwrap() else {
                unreachable!()
            };

            let mut corrupted = bytes.clone();
            corrupted[0] ^= 1;

            assert!(
                !scenario.exact(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    corrupted
                )]))
            );
            assert!(
                !scenario.exact(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![1, count as u64],
                    bytes.clone()
                )]))
            );
            assert!(
                !scenario.exact(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    bytes[..bytes.len() - 1].to_vec()
                )]))
            );

            let width = if scenario.dtype == "c64" { 4 } else { 8 };
            let mut dependent = bytes.clone();
            for pair in dependent.chunks_exact_mut(width * 2) {
                let (real, imag) = pair.split_at_mut(width);
                imag.copy_from_slice(real);
            }

            assert!(
                !scenario.law(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    dependent
                )]))
            );

            let value = if scenario.dtype == "c64" {
                2.0f32.to_le_bytes().to_vec()
            } else {
                2.0f64.to_le_bytes().to_vec()
            };
            assert!(
                !scenario.law(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    value.repeat(count * 2)
                )]))
            );
        }
    }
}

#[test]
fn complex_sampler_outputs_preserve_exact_bytes_on_forced_isa_and_worker_schedules() {
    let host = CpuFeatures::detect();

    for family in ["uniform", "normal"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.words.0[0] == 65_537)
        {
            for (suffix, available) in [("", true), ("_avx2", host.avx2() && host.fma())] {
                if !available {
                    continue;
                }
                for workers in [1, 2] {
                    if workers == 2 && !cfg!(feature = "parallel") {
                        continue;
                    }

                    let schedule = if workers == 1 {
                        "serial-scalar-cleanup"
                    } else {
                        "team2-scalar-cleanup"
                    };

                    let runtime = Runtime::builder()
                        .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                        .dispatch_trace_limit(8)
                        .dispatch_mode(DispatchMode::force_schedule(
                            (format!("{family}_cpu{suffix}"), "splitmix-substreams-v1"),
                            (schedule, workers),
                        ))
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    let observed = runtime.enter(|| actual(scenario));
                    assert!(
                        scenario.exact(&observed),
                        "{} {suffix}/{workers}",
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
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn complex_sampler_native_exact_overloads_have_both_component_means_and_half_variances() {
    for family in ["uniform", "normal"] {
        for scenario in scenarios(family) {
            let native = crate::worker::probe_native_case(
                &scenario.request("complex-native-probe").unwrap(),
                crate::worker::ProtocolLimits::default(),
            )
            .unwrap();
            assert!(scenario.law(&native), "{}", scenario.name());
        }
    }
}
