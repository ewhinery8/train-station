use super::{FAMILIES, cases, ledger_rows, scenarios};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn typed_join_cases_cover_new_dtypes_and_reject_seed_routing_faults() {
    assert_eq!(
        ledger_rows()
            .iter()
            .filter(|row| !row.scenario().contains("_transpose_"))
            .count(),
        81
    );
    assert_eq!(ledger_rows().len(), 111);
    assert_eq!(
        FAMILIES
            .iter()
            .flat_map(|family| scenarios(family))
            .filter(|scenario| scenario.dtype == scenario.other_dtype && scenario.matrix.is_none())
            .count(),
        45
    );

    for &family in FAMILIES {
        assert_eq!(
            cases(family).len(),
            if family == "compact_host" { 25 } else { 43 }
        );
        assert_eq!(
            cases(family)
                .iter()
                .filter(|case| !case.scenario.contains("_transpose_"))
                .count(),
            if family == "compact_host" { 15 } else { 33 }
        );

        for scenario in scenarios(family) {
            scenario.fixture().encode().unwrap();
            let expected = scenario.expected_grads();
            let output = scenario.expected_output();

            assert!(judge_outputs(std::slice::from_ref(&output), &output));
            assert!(!judge_outputs(&[], &output));
            assert!(!judge_outputs(
                &[EncodedTensor::new(vec![1, 1, 1], output.bytes().to_vec())],
                &output,
            ));

            if !output.bytes().is_empty() {
                let mut bytes = output.bytes().to_vec();
                bytes[0] ^= 1;
                assert!(!judge_outputs(
                    &[EncodedTensor::new(output.shape().to_vec(), bytes)],
                    &output,
                ));
            }

            assert!(judge_grads(&expected, &expected));
            assert!(!judge_grads(&[], &expected));

            if scenario.count != 0 {
                let GradSlot::Defined(gradient) = &expected[0] else {
                    unreachable!()
                };
                let mut bytes = gradient.bytes().to_vec();
                bytes[0] ^= 1;
                let mut faulty = expected.clone();
                faulty[0] = GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), bytes));

                assert!(!judge_grads(&faulty, &expected));
            }
            if expected.len() == 2 {
                assert!(!judge_grads(
                    &[GradSlot::Unused, expected[0].clone()],
                    &expected
                ));
            }
        }
    }
}

#[test]
fn mixed_join_oracles_preserve_promoted_width_and_project_real_cotangents() {
    for family in ["stack_host", "concatenate_host"] {
        let scenarios = scenarios(family);
        for scenario in scenarios.iter().filter(|scenario| scenario.count == 17) {
            let output = scenario.expected_output();
            let count = output.shape().iter().product::<u64>() as usize;

            assert_eq!(
                output.bytes().len(),
                count * crate::fixture::width_of_name(scenario.output_dtype)
            );

            let seed_dtype = if matches!(scenario.output_dtype, "f16" | "bf16") {
                "f32"
            } else {
                scenario.output_dtype
            };

            assert_eq!(
                scenario.seed().bytes().len(),
                count * crate::fixture::width_of_name(seed_dtype)
            );
        }

        let projection = scenarios
            .iter()
            .find(|scenario| {
                scenario.dtype == "f64" && scenario.other_dtype == "c64" && scenario.count == 1
            })
            .unwrap();
        let GradSlot::Defined(gradient) = &projection.expected_grads()[0] else {
            unreachable!()
        };

        assert_eq!(gradient.bytes(), 0.5f64.to_le_bytes());
        assert_eq!(&projection.seed().bytes()[8..16], &(-0.25f64).to_le_bytes());
    }
}

#[test]
fn transposed_join_oracles_route_output_and_cotangent_in_base_order() {
    for family in ["stack_host", "concatenate_host", "compact_host"] {
        let scenario = scenarios(family)
            .into_iter()
            .find(|scenario| scenario.name == "typed_join_f64_transpose_5_17")
            .unwrap();
        let output = scenario.expected_output();
        let at = |index: usize| {
            f64::from_le_bytes(
                output.bytes()[index * 8..(index + 1) * 8]
                    .try_into()
                    .unwrap(),
            )
        };

        assert_eq!(at(0), 0.5);
        assert_eq!(at(1), 0.5);
        assert_eq!(at(if family == "concatenate_host" { 34 } else { 17 }), 1.5);

        let GradSlot::Defined(gradient) = &scenario.expected_grads()[0] else {
            unreachable!()
        };
        assert_eq!(gradient.shape(), &[17, 5]);

        // Stored [column=0,row=1] receives logical [row=1,column=0].
        let output_index = if family == "concatenate_host" { 34 } else { 17 };
        assert_eq!(
            &gradient.bytes()[8..16],
            &scenario.seed().bytes()[output_index * 8..(output_index + 1) * 8]
        );
    }
}
