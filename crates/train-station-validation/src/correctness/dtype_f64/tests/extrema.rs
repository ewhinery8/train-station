//! Exact extrema targets and sensitivity of the independent forward and seeded-VJP checker.

use crate::correctness::oracle::{
    OracleStatus, WideOperand, forward_targets, score_targets, vjp_targets_with,
};

fn bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn extrema_forward_and_tie_split_oracles_reject_bit_faults() {
    let operands = [
        WideOperand {
            shape: vec![3],
            values: vec![-0.0, 1.0, 3.0],
            wide: true,
        },
        WideOperand {
            shape: vec![3],
            values: vec![0.0, 1.0, 2.0],
            wide: true,
        },
    ];

    for family in ["maximum_f64", "minimum_f64"] {
        let maximum = family == "maximum_f64";
        let expected = if maximum {
            [-0.0, 1.0, 3.0]
        } else {
            [-0.0, 1.0, 2.0]
        };

        let targets = forward_targets(family, &operands).unwrap();
        let correct = bytes(&expected);
        assert_eq!(
            score_targets(&targets.targets, &correct, false).status,
            OracleStatus::Pass
        );

        let mut faulty = correct.clone();
        faulty[8] ^= 1;
        assert_eq!(
            score_targets(&targets.targets, &faulty, false).status,
            OracleStatus::Fail
        );

        let gradients = vjp_targets_with(family, &operands, &[3.0, -2.0, 4.0], &[]).unwrap();
        let expected = if maximum {
            [[1.5, -1.0, 4.0], [1.5, -1.0, 0.0]]
        } else {
            [[1.5, -1.0, 0.0], [1.5, -1.0, 4.0]]
        };

        for (gradient, expected) in gradients.iter().zip(expected) {
            let correct = bytes(&expected);
            assert_eq!(
                score_targets(&gradient.targets, &correct, false).status,
                OracleStatus::Pass
            );

            let mut faulty = correct;
            faulty[0] ^= 1;
            assert_eq!(
                score_targets(&gradient.targets, &faulty, false).status,
                OracleStatus::Fail
            );
        }
    }
}

#[test]
fn extrema_half_forward_and_gradient_checkers_reject_bit_faults() {
    use crate::correctness::{CheckStatus, ComparisonPolicy, compare_values};
    use crate::worker::EncodedTensor;

    for family in ["maximum", "minimum"] {
        for brain in [false, true] {
            let scenario = crate::correctness::dtype_half::scenarios(family)
                .into_iter()
                .find(|scenario| {
                    scenario.brain == brain && scenario.name.ends_with("offset_tail_17")
                })
                .unwrap();

            for expected in std::iter::once(&scenario.output).chain(&scenario.gradients) {
                let expected_slice = std::slice::from_ref(expected);
                assert_eq!(
                    compare_values(expected_slice, expected_slice, ComparisonPolicy::I64).status(),
                    CheckStatus::Pass
                );

                let mut bytes = expected.bytes().to_vec();
                bytes[0] ^= 1;
                let faulty = EncodedTensor::new(expected.shape().to_vec(), bytes);
                assert_eq!(
                    compare_values(&[faulty], expected_slice, ComparisonPolicy::I64).status(),
                    CheckStatus::Fail
                );
            }
        }
    }
}

#[test]
fn half_extrema_enumerate_concrete_typed_schedules() {
    use crate::correctness::oracle::enumerate_force_configs;

    for family in ["maximum", "minimum"] {
        for brain in [false, true] {
            let scenario = crate::correctness::dtype_half::scenarios(family)
                .into_iter()
                .find(|scenario| {
                    scenario.brain == brain && scenario.name.ends_with("offset_tail_131075")
                })
                .unwrap();
            let configurations = enumerate_force_configs(family, 4, &scenario.fixture).unwrap();
            for path in configurations.iter().filter(|configuration| {
                configuration.available && configuration.configuration.is_none()
            }) {
                assert!(
                    configurations.iter().any(|configuration| {
                        configuration.name == path.name && configuration.configuration.is_some()
                    }),
                    "{family} {brain}: missing typed schedules for {}",
                    path.name
                );
            }

            assert!(configurations.iter().any(|configuration| {
                configuration.available && configuration.configuration.is_some()
            }));
        }
    }
}
