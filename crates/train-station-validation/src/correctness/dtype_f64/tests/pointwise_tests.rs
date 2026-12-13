//! Binary transcendental checker sensitivity and seeded configuration invariance.

use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

use crate::correctness::oracle::{
    OracleStatus, WideOperand, forward_targets, score_targets, vjp_targets_with,
};
use crate::worker::process::encode_tensor_bytes;
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor, ProtocolLimits};
use crate::{Fixture, ValidationError};

fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let features = [
        CpuFeatures::none(),
        CpuFeatures::none().with_sse2(host.sse2()),
        CpuFeatures::none()
            .with_sse2(host.sse2())
            .with_avx2(host.avx2())
            .with_fma(host.fma()),
    ];
    features
        .into_iter()
        .flat_map(|features| {
            [1, 2, 4].map(|workers| {
                Runtime::builder()
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap()
            })
        })
        .collect()
}

fn run(
    family: &str,
    fixture: &Fixture,
    seed: &[f64],
) -> Result<Vec<EncodedTensor>, ValidationError> {
    let imported = fixture.import_tracked(ProtocolLimits::DEFAULT)?;
    let outputs = CandidateRegistry::seed()?.invoke(CandidateCall {
        name: family,
        version: "1.0.0",
        attributes: &[],
        inputs: &imported.inputs,
    })?;

    let seed = Tensor::from_iter(seed.iter().copied(), outputs[0].shape())
        .and_then(|seed| seed.cast(outputs[0].dtype()))
        .map_err(crate::contract::operation_error)?;

    outputs[0]
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .map_err(crate::contract::operation_error)?;

    outputs
        .iter()
        .cloned()
        .chain(
            imported
                .leaves
                .iter()
                .filter_map(|leaf| leaf.as_ref().and_then(Tensor::grad)),
        )
        .map(|tensor| {
            Ok(EncodedTensor::new(
                tensor.shape().iter().map(|&extent| extent as u64).collect(),
                encode_tensor_bytes(&tensor)?,
            ))
        })
        .collect()
}

#[test]
fn pointwise_f64_forward_and_seeded_vjps_keep_bits_across_isa_worker_offsets_and_tails() {
    let runtimes = runtimes();
    for family in ["atan2_f64", "logaddexp_f64"] {
        for scenario in super::super::pointwise::scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.order == 1)
        {
            let mut baseline = None;
            for runtime in &runtimes {
                let actual = runtime.enter(|| {
                    let fixture = super::super::fixture(&scenario.operands).unwrap();
                    run(family, &fixture, scenario.seed.as_ref().unwrap()).unwrap()
                });
                if let Some(expected) = &baseline {
                    assert_eq!(&actual, expected, "{family}/{}", scenario.name);
                } else {
                    baseline = Some(actual);
                }
            }
        }
    }
}

#[test]
fn pointwise_half_forward_and_seeded_vjps_keep_bits_across_isa_workers_and_tails() {
    let runtimes = runtimes();
    for family in ["atan2", "logaddexp"] {
        for scenario in crate::correctness::dtype_half::scenarios(family) {
            let mut baseline = None;
            let seed = scenario
                .seed
                .iter()
                .map(|&value| f64::from(value))
                .collect::<Vec<_>>();
            for runtime in &runtimes {
                let actual = runtime.enter(|| run(family, &scenario.fixture, &seed).unwrap());
                let compare = crate::correctness::dtype_half::compare_power;
                assert_eq!(
                    compare(
                        &actual[..1],
                        std::slice::from_ref(&scenario.output),
                        scenario.brain
                    )
                    .status(),
                    crate::correctness::CheckStatus::Pass,
                    "{family}/{} forward",
                    scenario.name
                );
                assert_eq!(
                    compare(&actual[1..], &scenario.gradients, scenario.brain).status(),
                    crate::correctness::CheckStatus::Pass,
                    "{family}/{} VJP",
                    scenario.name
                );

                if let Some(expected) = &baseline {
                    assert_eq!(&actual, expected, "{family}/{}", scenario.name);
                } else {
                    baseline = Some(actual);
                }
            }
        }
    }
}

#[test]
fn pointwise_f64_oracles_reject_forward_and_nonuniform_gradient_faults() {
    let operands = [
        WideOperand {
            shape: vec![2],
            values: vec![0.5, -2.0],
            wide: true,
        },
        WideOperand {
            shape: vec![2],
            values: vec![1.0, 3.0],
            wide: true,
        },
    ];

    for family in ["atan2_f64", "logaddexp_f64"] {
        let targets = forward_targets(family, &operands).unwrap();
        let wrong = [10.0f64, 10.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>();

        assert_eq!(
            score_targets(&targets.targets, &wrong, false).status,
            OracleStatus::Fail
        );

        let gradients = vjp_targets_with(family, &operands, &[-2.0, 0.25], &[]).unwrap();
        for gradient in gradients {
            assert_eq!(
                score_targets(&gradient.targets, &wrong, false).status,
                OracleStatus::Fail
            );
        }
    }
}

#[test]
fn pointwise_half_oracle_rejects_a_gradient_class_fault_in_every_cell() {
    for family in ["atan2", "logaddexp"] {
        for brain in [false, true] {
            let scenario = crate::correctness::dtype_half::scenarios(family)
                .into_iter()
                .find(|scenario| scenario.brain == brain && scenario.name.ends_with("tail_17"))
                .unwrap();

            let mut faulty = scenario.gradients.clone();
            let mut bytes = faulty[0].bytes().to_vec();
            bytes[2..4].copy_from_slice(&(if brain { 0x7fc0u16 } else { 0x7e00u16 }).to_le_bytes());
            faulty[0] = EncodedTensor::new(faulty[0].shape().to_vec(), bytes);

            assert_eq!(
                crate::correctness::dtype_half::compare_power(&faulty, &scenario.gradients, brain)
                    .status(),
                crate::correctness::CheckStatus::Fail
            );
        }
    }
}

#[test]
fn pointwise_half_native_relation_rejects_bound_structure_class_sign_and_candidate_faults() {
    use crate::correctness::CheckStatus;
    use crate::correctness::dtype_half::pointwise_reference::{compare_forward, compare_vjp};
    use crate::worker::GradSlot;

    for family in ["atan2", "logaddexp"] {
        for brain in [false, true] {
            let scenario = crate::correctness::dtype_half::scenarios(family)
                .into_iter()
                .find(|scenario| scenario.brain == brain && scenario.name.ends_with("tail_1"))
                .unwrap();
            let expected = std::slice::from_ref(&scenario.output);
            assert_eq!(
                compare_forward(family, &scenario, (expected, expected)).status(),
                CheckStatus::Pass
            );

            for word in [
                0x7fc0u16,
                0x7e00,
                u16::from_le_bytes(scenario.output.bytes()[..2].try_into().unwrap()) + 16,
            ] {
                let faulty = EncodedTensor::new(vec![1], word.to_le_bytes().to_vec());
                assert_eq!(
                    compare_forward(family, &scenario, (expected, &[faulty])).status(),
                    CheckStatus::Fail
                );
            }

            let bad_shape = EncodedTensor::new(vec![1, 1], scenario.output.bytes().to_vec());
            assert_eq!(
                compare_forward(family, &scenario, (expected, &[bad_shape])).status(),
                CheckStatus::Fail
            );

            let zero = EncodedTensor::new(vec![1], vec![0, 0]);
            assert_eq!(
                compare_forward(family, &scenario, (&[zero], expected)).status(),
                CheckStatus::Fail
            );

            let gradients = scenario
                .gradients
                .iter()
                .cloned()
                .map(GradSlot::Defined)
                .collect::<Vec<_>>();
            assert_eq!(
                compare_vjp(family, &scenario, (&gradients, &gradients)).status(),
                CheckStatus::Pass
            );

            let mut faulty = gradients.clone();
            let mut bytes = scenario.gradients[1].bytes().to_vec();
            bytes[..2].copy_from_slice(&(if brain { 0x7fc0u16 } else { 0x7e00 }).to_le_bytes());
            faulty[1] = GradSlot::Defined(EncodedTensor::new(vec![1], bytes));

            assert_eq!(
                compare_vjp(family, &scenario, (&gradients, &faulty)).status(),
                CheckStatus::Fail
            );
            assert_eq!(
                compare_vjp(family, &scenario, (&faulty, &gradients)).status(),
                CheckStatus::Fail
            );
        }
    }

    for brain in [false, true] {
        let scenario = crate::correctness::dtype_half::scenarios("atan2")
            .into_iter()
            .find(|scenario| {
                scenario.brain == brain && scenario.name.ends_with("signed_zero_nan_inf")
            })
            .unwrap();

        let mut bytes = scenario.output.bytes().to_vec();
        bytes[..2].copy_from_slice(&0x8000u16.to_le_bytes());
        let faulty = EncodedTensor::new(scenario.output.shape().to_vec(), bytes);

        assert_eq!(
            compare_forward(
                "atan2",
                &scenario,
                (std::slice::from_ref(&scenario.output), &[faulty])
            )
            .status(),
            CheckStatus::Fail
        );
    }
}

#[test]
fn pointwise_f64_native_cancellation_bound_cannot_hide_candidate_zero_or_native_faults() {
    use crate::correctness::CheckStatus;
    use crate::correctness::oracle::pointwise_reference::compare_logaddexp_f64;

    let input = -std::f64::consts::LN_2;
    let operands = [
        WideOperand {
            shape: vec![1],
            values: vec![input],
            wide: true,
        },
        WideOperand {
            shape: vec![1],
            values: vec![input],
            wide: true,
        },
    ];

    let expected = crate::correctness::oracle::logaddexp_certified(input, input).0;
    let encoded = |value: f64| EncodedTensor::new(vec![1], value.to_le_bytes().to_vec());
    let candidate = [encoded(expected)];
    let native = [encoded(0.0)];

    assert_ne!(expected, 0.0);
    assert_eq!(
        compare_logaddexp_f64(&operands, (&candidate, &native)).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_logaddexp_f64(&operands, (&native, &native)).status(),
        CheckStatus::Fail
    );

    for wrong in [1.0e-12, f64::NAN, f64::INFINITY, -0.0] {
        assert_eq!(
            compare_logaddexp_f64(&operands, (&candidate, &[encoded(wrong)])).status(),
            CheckStatus::Fail
        );
    }

    let bad_shape = EncodedTensor::new(vec![1, 1], native[0].bytes().to_vec());
    assert_eq!(
        compare_logaddexp_f64(&operands, (&candidate, &[bad_shape])).status(),
        CheckStatus::Fail
    );
}

#[test]
fn pointwise_logaddexp_zero_with_negative_infinity_keeps_the_final_addition_sign() {
    use crate::correctness::CheckStatus;
    use crate::correctness::oracle::pointwise_reference::compare_logaddexp_f64;

    let operands = [
        WideOperand {
            shape: vec![1],
            values: vec![-0.0],
            wide: true,
        },
        WideOperand {
            shape: vec![1],
            values: vec![f64::NEG_INFINITY],
            wide: true,
        },
    ];

    let positive = [EncodedTensor::new(vec![1], 0.0f64.to_le_bytes().to_vec())];
    let negative = [EncodedTensor::new(
        vec![1],
        (-0.0f64).to_le_bytes().to_vec(),
    )];

    assert_eq!(
        compare_logaddexp_f64(&operands, (&positive, &positive)).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_logaddexp_f64(&operands, (&negative, &positive)).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare_logaddexp_f64(&operands, (&positive, &negative)).status(),
        CheckStatus::Fail
    );

    for brain in [false, true] {
        let scenario = crate::correctness::dtype_half::scenarios("logaddexp")
            .into_iter()
            .find(|scenario| scenario.brain == brain && scenario.name.ends_with("zero_infinite"))
            .unwrap();
        assert!(scenario.output.bytes().iter().all(|&byte| byte == 0));
        assert_eq!(
            crate::correctness::dtype_half::pointwise_reference::compare_forward(
                "logaddexp",
                &scenario,
                (
                    std::slice::from_ref(&scenario.output),
                    std::slice::from_ref(&scenario.output)
                )
            )
            .status(),
            CheckStatus::Pass
        );
    }
}

#[test]
fn pointwise_f64_native_relation_omits_unrepresentable_raw_metrics_without_changing_verdicts() {
    use crate::correctness::CheckStatus;
    use crate::correctness::oracle::pointwise_reference::compare_logaddexp_f64;

    let operands = [
        WideOperand {
            shape: vec![1],
            values: vec![f64::MAX],
            wide: true,
        },
        WideOperand {
            shape: vec![1],
            values: vec![-f64::MAX],
            wide: true,
        },
    ];

    let encoded = |value: f64| EncodedTensor::new(vec![1], value.to_le_bytes().to_vec());
    let candidate = [encoded(f64::MAX)];

    for (value, status) in [
        (-f64::MAX, CheckStatus::Fail),
        (f64::MAX.next_down(), CheckStatus::Pass),
    ] {
        let score = compare_logaddexp_f64(&operands, (&candidate, &[encoded(value)]));
        assert_eq!(score.status(), status);
        assert!(score.metrics().is_none());
        assert!(
            score
                .reason()
                .unwrap()
                .contains("raw_metrics=nonfinite-omitted")
        );
    }
}
