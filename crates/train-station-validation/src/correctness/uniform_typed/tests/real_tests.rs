use std::collections::HashSet;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BuiltinCpuProvider, Runtime};

use crate::contract::{ConstructionWords, RangeKind};
use crate::correctness::arange_typed::Expected;
use crate::correctness::uniform_typed::real::{RealScenario, scenarios};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, WorkerOutcome};

fn actual(scenario: RealScenario) -> WorkerOutcome {
    match scenario.candidate() {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().into(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

fn expected(scenario: RealScenario) -> WorkerOutcome {
    let Expected::Values { count, bytes } = scenario.expected().unwrap() else {
        panic!("values fixture");
    };
    WorkerOutcome::Outputs(vec![EncodedTensor::new(vec![count as u64], bytes)])
}

#[test]
fn real_constructor_cells_have_independent_oracles_and_unique_seed_obligations() {
    let mut ids = HashSet::new();
    let mut cells = HashSet::new();

    for family in ["uniform", "normal", "linspace"] {
        for scenario in scenarios(family) {
            let case = scenario.seed_case();
            assert!(ids.insert(case.obligation_ids[0].clone()));
            assert_eq!(
                RealScenario::decode(family, &case.attributes).unwrap(),
                scenario
            );
            assert_eq!(case.scenario, scenario.name());
            assert_eq!(case.contract.derivative_order_value(), 0);
            assert!(scenario.judge(&actual(scenario)), "{}", scenario.name());
            cells.insert((family, scenario.kind));

            if matches!(scenario.expected().unwrap(), Expected::Values { .. })
                && family != "linspace"
            {
                assert!(
                    scenario.judge_distribution(&expected(scenario)),
                    "{}",
                    scenario.name()
                );
            }
        }
    }

    assert_eq!(cells.len(), 9);
    assert_eq!(ids.len(), 66);
}

#[test]
fn real_constructor_registry_reaches_each_typed_boundary() {
    let registry = CandidateRegistry::seed().unwrap();

    for family in ["uniform", "normal", "linspace"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.words.0[0] <= 257)
        {
            let request = scenario.request("real-adapter").unwrap();
            let result = registry.invoke(CandidateCall {
                name: family,
                version: request.semantic_version(),
                attributes: request.attributes(),
                inputs: &[],
            });
            let outcome = match result {
                Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
                Err(error) => WorkerOutcome::Failure {
                    kind: error.kind(),
                    message: error.message().into(),
                    operation_kind: error.operation_kind(),
                    mutation_atomic: error.mutation_atomic(),
                },
            };

            assert!(scenario.judge(&outcome), "{}", scenario.name());
        }
    }
}

#[test]
fn real_constructor_judges_reject_value_shape_width_and_distribution_faults() {
    for family in ["uniform", "normal", "linspace"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| matches!(scenario.words.0[0], 17 | 257))
        {
            let Expected::Values { count, bytes } = scenario.expected().unwrap() else {
                continue;
            };
            let mut corrupted = bytes.clone();
            corrupted[0] ^= 1;
            assert!(
                !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    corrupted
                )]))
            );
            assert!(
                !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![1, count as u64],
                    bytes.clone()
                )]))
            );
            assert!(
                !scenario.judge(&WorkerOutcome::Outputs(vec![EncodedTensor::new(
                    vec![count as u64],
                    bytes[..bytes.len() - 1].to_vec()
                )]))
            );

            let case = scenario.seed_case();
            let honest = expected(scenario);
            let rows = super::super::real_execute::rows(&case, scenario, (&honest, None));
            assert!(rows.iter().any(|row| row.kind == CheckKind::ForwardValues
                && row.status == CheckStatus::Inconclusive));
        }

        if family == "linspace" {
            continue;
        }

        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.words.0[0] == 65_537)
        {
            let width = scenario.kind.dtype().element_stride();
            // A point mass at the correct mean passes the range check and fails variance/KS.
            let location = f64::from(f32::from_bits(scenario.words.0[3] as u32));
            let scale = f64::from(f32::from_bits(scenario.words.0[4] as u32));
            let value = location
                + if family == "uniform" {
                    scale * 0.5
                } else {
                    0.0
                };
            let bits = super::super::real_oracle::encode(scenario.kind, value).to_le_bytes();
            let bytes = bits[..width].repeat(65_537);

            assert!(!scenario.judge_distribution(&WorkerOutcome::Outputs(vec![
                EncodedTensor::new(vec![65_537], bytes)
            ])));
        }
    }
}

#[test]
fn real_constructor_outputs_are_bitwise_identical_across_forced_teams() {
    for family in ["uniform", "normal", "linspace"] {
        for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
            let scenario = RealScenario {
                family,
                kind,
                words: ConstructionWords([
                    65_537,
                    23,
                    7,
                    0,
                    u64::from(1.0f32.to_bits()),
                    u64::from(kind.code()),
                ]),
            };
            let expected = expected(scenario);

            for workers in [1, 2] {
                if workers == 2 && !cfg!(feature = "parallel") {
                    continue;
                }

                let version = scenario.contract().semantic_version();
                let runtime = Runtime::builder()
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                    .dispatch_trace_limit(4)
                    .dispatch_mode(DispatchMode::force_schedule(
                        (format!("{family}_cpu"), version),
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
                let observed = runtime.enter(|| actual(scenario));

                assert!(
                    scenario.judge(&observed),
                    "{} team {workers}",
                    scenario.name()
                );
                assert!(scenario.judge(&expected));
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

#[test]
fn real_constructor_wire_rejects_unknown_dtype_high_scalar_bits_and_bad_linspace_keys() {
    let base = [17, 23, 7, 0, u64::from(1.0f32.to_bits()), 4];

    for code in [0, 1, 2, 3, 16, 17, u64::MAX] {
        let mut words = base;
        words[5] = code;
        assert!(RealScenario::decode("uniform", &ConstructionWords(words).encode()).is_err());
    }

    let mut words = base;
    words[3] = 1 << 32;
    assert!(RealScenario::decode("normal", &ConstructionWords(words).encode()).is_err());
    words = base;
    words[1] = 0;
    assert!(RealScenario::decode("linspace", &ConstructionWords(words).encode()).is_err());

    for length in [0, 47, 49] {
        assert!(RealScenario::decode("uniform", &vec![0; length]).is_err());
    }
}

#[test]
fn real_constructor_refusal_order_and_half_overflow_are_checked_independently() {
    for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
        for family in ["uniform", "normal", "linspace"] {
            let mut scenario = RealScenario {
                family,
                kind,
                words: ConstructionWords([
                    0,
                    23,
                    7,
                    u64::from(f32::NAN.to_bits()),
                    0,
                    u64::from(kind.code()),
                ]),
            };
            assert!(scenario.judge(&actual(scenario)));
            scenario.words.0[0] = u64::MAX;
            assert!(scenario.judge(&actual(scenario)));
            scenario.words.0[3] = 0;
            assert!(scenario.judge(&actual(scenario)));
        }
    }

    let scenario = RealScenario {
        family: "normal",
        kind: RangeKind::F16,
        words: ConstructionWords([
            17,
            23,
            7,
            u64::from(65_504.0f32.to_bits()),
            u64::from(65_504.0f32.to_bits()),
            14,
        ]),
    };
    assert!(scenario.judge(&actual(scenario)));

    let Expected::Values { bytes, .. } = scenario.expected().unwrap() else {
        unreachable!()
    };

    assert!(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|lane| *lane == 0x7c00u16.to_le_bytes())
    );
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn real_constructor_libtorch_probes_cover_all_new_forward_cells() {
    let mut cells = HashSet::new();
    for family in ["uniform", "normal", "linspace"] {
        for scenario in scenarios(family) {
            let request = scenario.request("real-native-probe").unwrap();
            let native = crate::worker::probe_native_case(
                &request,
                crate::worker::ProtocolLimits::default(),
            )
            .unwrap_or_else(|error| WorkerOutcome::Failure {
                kind: error.kind(),
                message: error.message().into(),
                operation_kind: error.operation_kind(),
                mutation_atomic: error.mutation_atomic(),
            });

            let holds = if family == "linspace"
                || matches!(scenario.expected().unwrap(), Expected::Error(_))
            {
                scenario.judge(&native)
            } else {
                scenario.judge_distribution(&native)
            };

            assert!(holds, "{}: {native:?}", scenario.name());
            cells.insert((family, scenario.kind));
        }
    }
    assert_eq!(cells.len(), 9);
}

#[test]
fn normal_ks_cdf_agrees_with_independent_quadrature() {
    for point in [
        -8.5f64, -4.0, -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 4.0, 8.5,
    ] {
        let count = 4096;
        let step = point.abs() / count as f64;
        let density =
            |value: f64| (-value * value / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let mut area = density(0.0) + density(point.abs());
        for index in 1..count {
            area += (if index % 2 == 0 { 2.0 } else { 4.0 }) * density(index as f64 * step);
        }
        let cumulative = 0.5 + point.signum() * area * step / 3.0;

        assert!((super::super::real_judge::normal_cdf(point) - cumulative).abs() < 1e-6);
    }
}
