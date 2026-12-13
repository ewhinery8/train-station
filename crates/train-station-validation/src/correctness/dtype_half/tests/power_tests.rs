//! Seeded power parity, independent accuracy and checker-sensitivity controls.

use train_station::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use train_station::{BackwardOptions, Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

use super::super::{Scenario, compare_power, encode, packed, scenarios};
use crate::correctness::CheckStatus;
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, ProtocolLimits};

fn encoded(tensor: &Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&extent| extent as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

fn runtime(features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut result = vec![runtime(CpuFeatures::none())];

    if host.sse2() {
        result.push(runtime(CpuFeatures::none().with_sse2(true)));
    }
    if host.avx2() && host.fma() {
        result.push(runtime(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        ));
    }

    result
}

fn seed(scenario: &Scenario) -> Tensor {
    let tensor = if scenario.brain {
        Tensor::from_slice(
            &scenario
                .seed
                .iter()
                .map(|&value| Bf16::from_bits(encode(f64::from(value), true)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    } else {
        Tensor::from_slice(
            &scenario
                .seed
                .iter()
                .map(|&value| F16::from_bits(encode(f64::from(value), false)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };

    tensor
        .reshape(
            &scenario
                .output
                .shape()
                .iter()
                .map(|&extent| extent as usize)
                .collect::<Vec<_>>(),
        )
        .unwrap()
}

fn candidate(family: &str, scenario: &Scenario) -> (Vec<EncodedTensor>, Vec<EncodedTensor>) {
    let registry = CandidateRegistry::seed().unwrap();
    let imported = scenario
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();

    let outputs = registry
        .invoke(CandidateCall {
            name: family,
            version: "1.0.0",
            attributes: &scenario.attributes,
            inputs: &imported.inputs,
        })
        .unwrap();

    outputs[0]
        .backward_with(BackwardOptions::new().with_seed(seed(scenario)))
        .unwrap();

    let gradients = imported
        .leaves
        .iter()
        .map(|leaf| {
            let gradient = leaf.as_ref().unwrap().grad().unwrap();
            assert_eq!(
                gradient.dtype().name(),
                if scenario.brain { "bf16" } else { "f16" }
            );
            encoded(&gradient)
        })
        .collect();

    (outputs.iter().map(encoded).collect(), gradients)
}

fn judge(scenario: &Scenario, actual: &(Vec<EncodedTensor>, Vec<EncodedTensor>)) {
    let adjusted = scenario.name.ends_with(if scenario.brain {
        "adjusted_midpoint_bf16"
    } else {
        "adjusted_midpoint_f16"
    });

    if scenario.name.ends_with(if scenario.brain {
        "double_round_bf16"
    } else {
        "double_round_f16"
    }) || adjusted
    {
        // Slot 13 is base 2 with seed -1; the F32 midpoint ties to the even half exponent.
        assert_eq!(
            &scenario.output.bytes()[26..28],
            &encode(if adjusted { 4.0 } else { 2.0 }, scenario.brain).to_le_bytes()
        );
        assert_eq!(
            &scenario.gradients[0].bytes()[26..28],
            &encode(if adjusted { -4.0 } else { -1.0 }, scenario.brain).to_le_bytes()
        );
    }

    assert_eq!(
        compare_power(
            &actual.0,
            std::slice::from_ref(&scenario.output),
            scenario.brain
        )
        .status(),
        CheckStatus::Pass,
        "{} forward {:?} != {:?}",
        scenario.name,
        actual.0,
        scenario.output
    );
    assert_eq!(
        compare_power(&actual.1, &scenario.gradients, scenario.brain).status(),
        CheckStatus::Pass,
        "{} seeded VJP {:?} != {:?}",
        scenario.name,
        actual.1,
        scenario.gradients
    );
}

#[test]
fn half_power_nonuniform_vjps_and_forward_are_invariant_on_every_isa() {
    let runtimes = runtimes();
    let mut rows_checked = 0;

    for family in ["pow", "pow_scalar"] {
        for scenario in scenarios(family) {
            if !scenario.output.bytes().is_empty() {
                let configs = crate::correctness::oracle::enumerate_force_configs_with(
                    family,
                    4,
                    &scenario.fixture,
                    &scenario.attributes,
                )
                .unwrap();
                assert!(
                    configs.iter().any(|config| config.available
                        && config.configuration.as_deref() == Some("strided-direct-serial")),
                    "{} missing eligible half schedules",
                    scenario.name
                );
            }

            let mut baseline = None;
            for runtime in &runtimes {
                let actual = runtime.enter(|| candidate(family, &scenario));
                judge(&scenario, &actual);
                if let Some(expected) = &baseline {
                    assert_eq!(&actual, expected, "{} configuration bits", scenario.name);
                } else {
                    baseline = Some(actual);
                }
            }

            rows_checked += 1;
        }
    }

    assert!(rows_checked >= 36);
}

#[test]
fn half_power_offset_tail_vjps_are_invariant_across_isa_and_worker_teams() {
    use train_station::kernel::{DispatchMode, IsaLane};

    for family in ["pow", "pow_scalar"] {
        for brain in [false, true] {
            let scenario = super::super::power::team_scenario(family, brain);
            let mut baseline = None;

            for serial in runtimes() {
                let features = serial.cpu_features();
                let (suffix, expected_isa) = if features.avx2() {
                    ("avx2", IsaLane::Avx2)
                } else if features.sse2() {
                    ("sse", IsaLane::Sse)
                } else {
                    ("scalar", IsaLane::Scalar)
                };

                for workers in [1, 2, 4] {
                    let prefix = if family == "pow" {
                        "pow"
                    } else {
                        "pow_scalar_float"
                    };
                    let kernel = format!("{prefix}_cpu_{suffix}");
                    let version = "1.0.0";

                    let runtime = Runtime::builder()
                        .cpu_features(features)
                        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                        .dispatch_trace_limit(64)
                        .dispatch_mode(DispatchMode::force(&kernel, version))
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    let admitted_workers = runtime
                        .cpu_executor()
                        .client_worker_limit(runtime.cpu_client());
                    assert!(admitted_workers <= workers as usize);
                    if !cfg!(feature = "parallel") {
                        assert_eq!(admitted_workers, 1);
                    }

                    let actual = runtime.enter(|| candidate(family, &scenario));
                    judge(&scenario, &actual);

                    if let Some(expected) = &baseline {
                        assert_eq!(
                            &actual, expected,
                            "{} {suffix} team{workers} bits",
                            scenario.name
                        );
                    } else {
                        baseline = Some(actual);
                    }

                    let paths = runtime.selected_paths();
                    let forward = paths.iter().find(|path| path.name == kernel).unwrap();
                    // The shared forward span classifier keeps stride-2 elements serial.
                    assert_eq!(forward.workers(), 1);
                    assert_eq!(forward.isa(), IsaLane::Scalar);
                    assert_eq!(forward.configuration().name(), "strided-direct-serial");

                    let adjoints: Vec<_> = paths
                        .iter()
                        .filter(|path| path.name.starts_with("adjoint_"))
                        .collect();
                    assert_eq!(adjoints.len(), 1);

                    for path in adjoints {
                        if family == "pow" {
                            assert_eq!(path.name, "adjoint_fused_pair_cpu");
                            assert_eq!(path.workers() as usize, admitted_workers);
                            assert_eq!(path.isa(), expected_isa);
                        } else {
                            // The binary scalar adjoint shares the stride-2 serial fallback.
                            assert_eq!(path.name, "adjoint_pointwise_cpu");
                            assert_eq!(path.workers(), 1);
                            assert_eq!(path.isa(), IsaLane::Scalar);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_power_native_nonuniform_vjps_match_independent_staged_oracles() {
    use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome, probe_native_case};

    let mut rows_checked = 0;

    for family in ["pow", "pow_scalar"] {
        for scenario in scenarios(family) {
            let request = CaseRequest::new(
                &scenario.name,
                (family, "1.0.0"),
                (
                    scenario.attributes.clone(),
                    scenario.fixture.encode().unwrap(),
                ),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(packed(
                &scenario.seed,
                &scenario
                    .output
                    .shape()
                    .iter()
                    .map(|&extent| extent as usize)
                    .collect::<Vec<_>>(),
                scenario.brain,
                true,
            ));

            let outcome = probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();
            let WorkerOutcome::Checked { outputs, grads, .. } = outcome else {
                panic!("native {} did not return a checked VJP", scenario.name);
            };

            let gradients = grads
                .into_iter()
                .map(|slot| {
                    let GradSlot::Defined(gradient) = slot else {
                        panic!("native {} lost a gradient", scenario.name);
                    };
                    gradient
                })
                .collect();

            judge(&scenario, &(outputs, gradients));
            rows_checked += 1;
        }
    }

    assert!(rows_checked >= 36);
}

#[test]
fn half_power_gate_rejects_value_class_sign_shape_width_and_gradient_faults() {
    for brain in [false, true] {
        let expected = packed(&[1.0, -0.0, f32::INFINITY, f32::NAN], &[4], brain, false);
        assert_eq!(
            compare_power(
                std::slice::from_ref(&expected),
                std::slice::from_ref(&expected),
                brain
            )
            .status(),
            CheckStatus::Pass
        );

        for values in [
            [1.5, -0.0, f32::INFINITY, f32::NAN],
            [1.0, 0.0, f32::INFINITY, f32::NAN],
            [1.0, -0.0, f32::NEG_INFINITY, f32::NAN],
            [1.0, -0.0, f32::INFINITY, 0.0],
        ] {
            let fault = packed(&values, &[4], brain, false);
            assert_eq!(
                compare_power(&[fault], std::slice::from_ref(&expected), brain).status(),
                CheckStatus::Fail
            );
        }

        for fault in [
            EncodedTensor::new(vec![2, 2], expected.bytes().to_vec()),
            EncodedTensor::new(vec![4], vec![0; 7]),
            EncodedTensor::new(vec![4], vec![0; 16]),
        ] {
            assert_eq!(
                compare_power(&[fault], std::slice::from_ref(&expected), brain).status(),
                CheckStatus::Fail
            );
        }

        let mut gradient = scenarios("pow")
            .into_iter()
            .find(|scenario| scenario.brain == brain && scenario.name.ends_with("offset_n33"))
            .unwrap()
            .gradients;
        let expected_gradient = gradient.clone();
        let mut bytes = gradient[0].bytes().to_vec();
        bytes[2..4].copy_from_slice(&encode(1.0, brain).to_le_bytes());
        gradient[0] = EncodedTensor::new(gradient[0].shape().to_vec(), bytes);

        assert_eq!(
            compare_power(&gradient, &expected_gradient, brain).status(),
            CheckStatus::Fail
        );
    }
}

#[test]
fn half_scalar_power_checks_finite_exponent_range_even_for_empty_tensors() {
    use train_station::ErrorKind;

    for brain in [false, true] {
        let maximum = super::super::decode(if brain { 0x7f7f } else { 0x7bff }, brain);

        for count in [0, 1] {
            let values = vec![1.25; count];
            let (base, input) = super::super::operand("base", &values, &[count], (brain, false));
            let fixture = crate::Fixture::new(vec![base], vec![input]);
            let tensor = fixture.import().unwrap().remove(0);

            for exponent in [maximum.next_up(), -maximum.next_up(), 1.0e300, -1.0e300] {
                let error = tensor
                    .pow_scalar(exponent)
                    .expect_err("finite overflow refused");
                assert_eq!(
                    error.kind(),
                    ErrorKind::Dtype,
                    "brain={brain} n={count} exponent={exponent}"
                );
            }

            for exponent in [
                maximum,
                -maximum,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let output = tensor.pow_scalar(exponent).unwrap();
                assert_eq!(encoded(&output).bytes().len(), count * 2);
            }
        }
    }
}

#[test]
fn half_scalar_power_vjp_checks_the_adjusted_exponent_range() {
    use train_station::ErrorKind;

    for count in [0, 1] {
        let tensor = Tensor::from_slice(&vec![F16::from_f32(1.0); count])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = tensor.pow_scalar(-65504.0).unwrap();
        assert_eq!(encoded(&output).bytes().len(), count * 2);

        let error = output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&vec![F16::from_f32(1.0); count]).unwrap()),
            )
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert!(tensor.grad().is_none());
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn half_scalar_power_native_checks_finite_and_adjusted_exponent_ranges() {
    use crate::worker::{CaseRequest, RunKind, WorkerOutcome, probe_native_case};
    use train_station::ErrorKind;

    for brain in [false, true] {
        let maximum = super::super::decode(if brain { 0x7f7f } else { 0x7bff }, brain);

        for count in [0, 1] {
            let values = vec![1.25; count];
            let (base, input) = super::super::operand("base", &values, &[count], (brain, false));
            let fixture = crate::Fixture::new(vec![base], vec![input]);

            for exponent in [
                maximum.next_up(),
                -maximum.next_up(),
                1.0e300,
                -1.0e300,
                maximum,
                -maximum,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let request = CaseRequest::new(
                    "half-power-scalar-range",
                    ("pow_scalar", "1.0.0"),
                    (exponent.to_le_bytes().to_vec(), fixture.encode().unwrap()),
                );

                let outcome = probe_native_case(&request, ProtocolLimits::DEFAULT);
                if exponent.is_finite() && exponent.abs() > maximum {
                    let error = outcome.expect_err("native finite overflow refused");
                    assert_eq!(error.kind(), crate::ValidationErrorKind::Operation);
                    assert_eq!(error.operation_kind(), Some(ErrorKind::Dtype));
                } else {
                    let outcome = outcome.unwrap();
                    assert!(
                        matches!(
                            outcome,
                            WorkerOutcome::Checked { .. } | WorkerOutcome::Outputs(_)
                        ),
                        "brain={brain} n={count} exponent={exponent}: {outcome:?}"
                    );
                }
            }

            if !brain {
                let request = CaseRequest::new(
                    "half-power-adjusted-range",
                    ("pow_scalar", "1.0.0"),
                    (
                        (-65504.0f64).to_le_bytes().to_vec(),
                        fixture.encode().unwrap(),
                    ),
                )
                .with_run_kind(RunKind::Vjp)
                .with_seed(packed(&vec![1.0; count], &[count], brain, true));
                let error = probe_native_case(&request, ProtocolLimits::DEFAULT)
                    .expect_err("native adjusted exponent overflow refused");
                assert_eq!(error.kind(), crate::ValidationErrorKind::Operation);
                assert_eq!(error.operation_kind(), Some(ErrorKind::Dtype));
            }
        }
    }
}
