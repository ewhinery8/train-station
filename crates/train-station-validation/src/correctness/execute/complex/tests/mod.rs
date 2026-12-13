#[cfg(feature = "libtorch-reference")]
pub(super) mod mul_native;
#[cfg(feature = "libtorch-reference")]
pub(super) mod native;
#[cfg(feature = "libtorch-reference")]
pub(super) mod projection_native;
#[cfg(feature = "libtorch-reference")]
pub(super) mod reduction_native;

use super::{CheckStatus, EncodedTensor, GradSlot, dtype_complex, gradients, judge};
use crate::worker::{CandidateCall, CandidateRegistry};

#[test]
fn complex_product_subnormal_quotient_vjp_rejects_the_ideal_finite_seed() {
    let scenarios = dtype_complex::scenarios("product");
    let mut observations = 0;
    for scenario in scenarios
        .iter()
        .filter(|scenario| scenario.name.ends_with("_reduce_subnormal"))
    {
        let expected = &scenario.gradients[0];
        assert_eq!(expected.shape(), &[1]);

        let components: Vec<_> = if scenario.narrow {
            expected
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f64::from(f32::from_le_bytes(*bytes)))
                .collect()
        } else {
            expected
                .bytes()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| f64::from_le_bytes(*bytes))
                .collect()
        };

        assert_eq!(components.len(), 2);
        assert!(components.iter().all(|value| value.is_nan()));
        let ideal = EncodedTensor::new(vec![1], scenario.seed.bytes().to_vec());
        assert_eq!(
            gradients(
                &[GradSlot::Defined(ideal)],
                &[GradSlot::Defined(expected.clone())],
                scenario.narrow
            )
            .0,
            CheckStatus::Fail
        );

        observations += 1;
    }

    assert_eq!(observations, 2);
}

#[test]
fn complex_ieee_and_gradient_faults_are_rejected_by_the_actual_gate() {
    for narrow in [true, false] {
        let encode = |values: [f64; 4]| {
            EncodedTensor::new(
                vec![2],
                if narrow {
                    values
                        .into_iter()
                        .flat_map(|value| (value as f32).to_le_bytes())
                        .collect()
                } else {
                    values.into_iter().flat_map(f64::to_le_bytes).collect()
                },
            )
        };

        let expected = encode([f64::INFINITY, f64::NEG_INFINITY, -0.0, f64::NAN]);
        assert_eq!(
            judge(
                std::slice::from_ref(&expected),
                std::slice::from_ref(&expected),
                narrow
            )
            .0,
            CheckStatus::Pass
        );

        for fault in [
            [f64::NEG_INFINITY, f64::NEG_INFINITY, -0.0, f64::NAN],
            [f64::INFINITY, f64::NEG_INFINITY, 0.0, f64::NAN],
            [f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0],
        ] {
            let actual = encode(fault);
            assert_eq!(
                judge(
                    std::slice::from_ref(&actual),
                    std::slice::from_ref(&expected),
                    narrow
                )
                .0,
                CheckStatus::Fail
            );
            assert_eq!(
                gradients(
                    &[GradSlot::Defined(actual)],
                    &[GradSlot::Defined(expected.clone())],
                    narrow
                )
                .0,
                CheckStatus::Fail
            );
        }

        assert_eq!(
            gradients(&[GradSlot::Unused], &[GradSlot::Defined(expected)], narrow).0,
            CheckStatus::Fail
        );
    }
}

#[test]
fn independent_complex_oracle_matrix_and_faults_use_the_actual_gate() {
    let faults = independent_matrix(
        dtype_complex::FAMILIES
            .iter()
            .chain(dtype_complex::MATH_FAMILIES)
            .copied(),
    );
    assert!(faults > 100);
}

#[test]
fn independent_complex_mul_matrix_and_faults_use_the_actual_gate() {
    assert!(independent_matrix(["mul"]) > 0);
}

#[test]
fn independent_complex_power_matrix_rejects_a_planted_fault() {
    assert!(independent_matrix(["pow", "pow_scalar"]) > 0);
}

#[test]
fn packed_complex_matmul_schedules_pass_independent_forward_vjp_and_fault_gates() {
    use crate::correctness::oracle::enumerate_force_configs;
    use train_station::kernel::DispatchMode;
    use train_station::{BuiltinCpuProvider, Runtime};

    let scenario = dtype_complex::scenarios("matmul")
        .into_iter()
        .find(|scenario| scenario.name.ends_with("c64_matmul_8"))
        .unwrap();

    let configs = enumerate_force_configs("matmul", 1, &scenario.fixture).unwrap();
    let mut kernels = 0;
    for config in configs
        .into_iter()
        .filter(|config| config.available && config.name.starts_with("matmul_complex_packed_"))
    {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .dispatch_trace_limit(128)
            .dispatch_mode(DispatchMode::force_schedule(
                (&config.name, &config.version),
                (
                    config.configuration.as_deref().unwrap(),
                    config.workers.unwrap(),
                ),
            ))
            .build()
            .unwrap();

        assert!(runtime.enter(|| independent_matrix(["matmul"])) > 0);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == config.name)
        );

        kernels += 1;
    }

    assert!(kernels > 0);
}

fn independent_matrix(families: impl IntoIterator<Item = &'static str>) -> usize {
    let registry = CandidateRegistry::seed().unwrap();
    let mut faults = 0;
    for family in families {
        for scenario in dtype_complex::scenarios(family) {
            // A family without a gradient row records nothing (complex `silu` refuses to).
            let (inputs, leaves) = if dtype_complex::has_gradient(family) {
                let imported = scenario
                    .fixture
                    .import_tracked(crate::worker::ProtocolLimits::DEFAULT)
                    .unwrap();
                (imported.inputs, imported.leaves)
            } else {
                (scenario.fixture.import().unwrap(), Vec::new())
            };

            let outputs = registry
                .invoke(CandidateCall {
                    name: family,
                    version: "1.0.0",
                    attributes: &scenario.attributes,
                    inputs: &inputs,
                })
                .unwrap();
            let actual = EncodedTensor::new(
                outputs[0].shape().iter().map(|&dim| dim as u64).collect(),
                crate::worker::process::encode_tensor_bytes(&outputs[0]).unwrap(),
            );

            let compare = |actual: &EncodedTensor, expected: &EncodedTensor, order| {
                if dtype_complex::is_math(family) {
                    let rule = dtype_complex::math_rule(family, order, &scenario, false);
                    dtype_complex::judge_math(rule, actual, expected, scenario.narrow)
                } else {
                    judge(
                        std::slice::from_ref(actual),
                        std::slice::from_ref(expected),
                        scenario.narrow,
                    )
                }
            };

            assert_eq!(
                compare(&actual, &scenario.output, 0).0,
                CheckStatus::Pass,
                "{family}/{}",
                scenario.name
            );

            if !actual.bytes().is_empty() {
                let mut bytes = actual.bytes().to_vec();
                if scenario.narrow {
                    bytes[..4].copy_from_slice(&12345.0f32.to_le_bytes());
                } else {
                    bytes[..8].copy_from_slice(&12345.0f64.to_le_bytes());
                }
                assert_eq!(
                    compare(
                        &EncodedTensor::new(actual.shape().to_vec(), bytes),
                        &scenario.output,
                        0
                    )
                    .0,
                    CheckStatus::Fail
                );
                faults += 1;
            }

            if !dtype_complex::has_gradient(family) {
                continue;
            }

            let shape: Vec<_> = scenario
                .seed
                .shape()
                .iter()
                .map(|&dim| dim as usize)
                .collect();
            let seed = if family == "abs" {
                if scenario.narrow {
                    train_station::Tensor::from_iter(
                        scenario
                            .seed
                            .bytes()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|bytes| f32::from_le_bytes(*bytes)),
                        &shape,
                    )
                } else {
                    train_station::Tensor::from_iter(
                        scenario
                            .seed
                            .bytes()
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|bytes| f64::from_le_bytes(*bytes)),
                        &shape,
                    )
                }
            } else if scenario.narrow {
                train_station::Tensor::from_iter(
                    scenario
                        .seed
                        .bytes()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|bytes| {
                            train_station::C64::new(
                                f32::from_le_bytes(bytes[..4].try_into().unwrap()),
                                f32::from_le_bytes(bytes[4..].try_into().unwrap()),
                            )
                        }),
                    &shape,
                )
            } else {
                train_station::Tensor::from_iter(
                    scenario
                        .seed
                        .bytes()
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .map(|bytes| {
                            train_station::C128::new(
                                f64::from_le_bytes(bytes[..8].try_into().unwrap()),
                                f64::from_le_bytes(bytes[8..].try_into().unwrap()),
                            )
                        }),
                    &shape,
                )
            }
            .unwrap();

            outputs[0]
                .backward_with(
                    train_station::BackwardOptions::new()
                        .with_seed(seed)
                        .with_retain(false),
                )
                .unwrap();

            let actual: Vec<_> = leaves
                .iter()
                .map(|input| {
                    let gradient = input.as_ref().unwrap().grad().unwrap();
                    GradSlot::Defined(EncodedTensor::new(
                        gradient.shape().iter().map(|&dim| dim as u64).collect(),
                        crate::worker::process::encode_tensor_bytes(&gradient).unwrap(),
                    ))
                })
                .collect();

            let expected: Vec<_> = scenario
                .gradients
                .iter()
                .cloned()
                .map(GradSlot::Defined)
                .collect();

            let (status, reason) = super::gradients_with(&actual, &expected, |actual, expected| {
                compare(actual, expected, 1)
            });

            assert_eq!(
                status,
                CheckStatus::Pass,
                "{family}/{} gradients: {reason:?}; observed={:?} expected={:?}",
                scenario.name,
                actual
                    .iter()
                    .filter_map(|slot| if let GradSlot::Defined(tensor) = slot {
                        Some((
                            tensor.shape(),
                            &tensor.bytes()[..tensor.bytes().len().min(64)],
                        ))
                    } else {
                        None
                    })
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .filter_map(|slot| if let GradSlot::Defined(tensor) = slot {
                        Some((
                            tensor.shape(),
                            &tensor.bytes()[..tensor.bytes().len().min(64)],
                        ))
                    } else {
                        None
                    })
                    .collect::<Vec<_>>()
            );

            if matches!(family, "matmul" | "product" | "mean")
                && let Some(GradSlot::Defined(gradient)) = actual.first()
                && !gradient.bytes().is_empty()
            {
                let mut bytes = gradient.bytes().to_vec();
                if scenario.narrow {
                    bytes[..4].copy_from_slice(&12345.0f32.to_le_bytes());
                } else {
                    bytes[..8].copy_from_slice(&12345.0f64.to_le_bytes());
                }
                let mut corrupted = actual.clone();
                corrupted[0] =
                    GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes));
                assert_eq!(
                    gradients(&corrupted, &expected, scenario.narrow).0,
                    CheckStatus::Fail
                );
                faults += 1;
            }
        }
    }

    faults
}

#[test]
fn independent_complex_product_and_mean_forward_and_vjp_faults_are_rejected() {
    // Every nonempty forward and gradient payload is corrupted through the actual gate.
    assert!(independent_matrix(["product", "mean"]) > 200);
}
