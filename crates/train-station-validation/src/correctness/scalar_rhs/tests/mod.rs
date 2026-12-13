use crate::ValidationOperation;
use crate::correctness::scalar_rhs::{FAMILIES, same, scenarios};
use crate::worker::process::encode_outputs;
use crate::worker::{EncodedTensor, WorkerOutcome};

fn candidate(
    family: &str,
    rhs: &train_station::tensor::ScalarRhs,
    inputs: &[train_station::Tensor],
) -> Result<Vec<train_station::Tensor>, crate::ValidationError> {
    use crate::contract::{
        AddScalarValidation, DivScalarValidation, FmodScalarValidation, MulScalarValidation,
        RemainderScalarValidation, SubScalarValidation,
    };

    match family {
        "add_scalar" => AddScalarValidation::candidate(rhs, inputs),
        "sub_scalar" => SubScalarValidation::candidate(rhs, inputs),
        "mul_scalar" => MulScalarValidation::candidate(rhs, inputs),
        "div_scalar" => DivScalarValidation::candidate(rhs, inputs),
        "remainder_scalar" => RemainderScalarValidation::candidate(rhs, inputs),
        "fmod_scalar" => FmodScalarValidation::candidate(rhs, inputs),
        _ => unreachable!(),
    }
}

#[test]
fn scalar_overload_rows_cover_all_input_classes_and_reject_each_value_fault() {
    for &family in FAMILIES {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.layout == "tail" && !scenario.gradient)
        {
            let input = scenario.fixture().import().unwrap();
            let output = candidate(family, &scenario.typed_scalar(), &input);

            if let Some(kind) = scenario.error() {
                assert_eq!(
                    output.err().unwrap().operation_kind(),
                    Some(kind),
                    "{family} {}",
                    scenario.dtype
                );
                continue;
            }

            let output = output.unwrap();
            assert_eq!(
                output[0].dtype().name(),
                scenario.result_dtype(),
                "{family} {}",
                scenario.dtype
            );

            let WorkerOutcome::Outputs(output) = encode_outputs(&output).unwrap() else {
                panic!("outputs");
            };
            let expected = scenario.expected();
            assert!(
                same(scenario.result_dtype(), &output[0], &expected),
                "{family} {}",
                scenario.dtype
            );

            let mut bytes = expected.bytes().to_vec();
            bytes.fill(0xff);
            let wrong = EncodedTensor::new(expected.shape().to_vec(), bytes);
            assert!(
                !same(scenario.result_dtype(), &wrong, &expected),
                "{family} {}",
                scenario.dtype
            );

            assert!(!scenario.configs().is_empty());
        }
    }
}

#[test]
fn scalar_overloads_have_no_unclassified_input_cells_or_unbacked_gradient_rows() {
    let rows = super::ledger_rows();
    for &family in FAMILIES {
        for &dtype in super::DTYPES {
            assert!(rows.iter().any(|row| row.family() == family
                && row.dtype() == dtype
                && row.derivative_order() == 0));
        }

        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.gradient)
        {
            assert!(scenario.error().is_none());
            assert!(scenario.has_reference());
            assert!(
                scenario
                    .row()
                    .checks()
                    .contains(&crate::correctness::CheckKind::GradientOracle)
            );
            assert_eq!(scenario.gradients().len(), 1);
        }
    }
}

#[test]
fn scalar_overload_empty_views_nonfinite_and_f64_scalar_precision_match_independent_expectations() {
    for &family in FAMILIES {
        for scenario in scenarios(family).into_iter().filter(|scenario| {
            !scenario.gradient && scenario.error().is_none() && scenario.layout != "tail"
        }) {
            let output = candidate(
                family,
                &scenario.typed_scalar(),
                &scenario.fixture().import().unwrap(),
            )
            .unwrap();

            let WorkerOutcome::Outputs(output) = encode_outputs(&output).unwrap() else {
                panic!("outputs");
            };

            assert!(
                same(scenario.result_dtype(), &output[0], &scenario.expected()),
                "{family} {} {}",
                scenario.dtype,
                scenario.layout
            );
        }
    }
}

#[test]
fn integral_and_bool_scalar_classes_have_exact_attributes_and_one_case_per_ledger_row() {
    use crate::correctness::scalar_rhs::ScalarClass;
    use crate::worker::CandidateAttributes;

    for &family in FAMILIES {
        let cases = super::cases(family);
        for scalar_class in [ScalarClass::Int, ScalarClass::Bool] {
            for dtype in ["i64", "u8", "f32", "f64"] {
                for layout in ["empty", "scalar", "tail"] {
                    let scenario = scenarios(family)
                        .into_iter()
                        .find(|scenario| {
                            scenario.scalar_class == scalar_class
                                && scenario.dtype == dtype
                                && scenario.layout == layout
                                && !scenario.gradient
                        })
                        .unwrap();

                    let attributes = scenario.attributes();
                    assert_eq!(
                        train_station::tensor::ScalarRhs::decode(&attributes).unwrap(),
                        scenario.typed_scalar()
                    );

                    let matching: Vec<_> = cases
                        .iter()
                        .filter(|case| case.scenario == scenario.name())
                        .collect();
                    assert_eq!(matching.len(), 1);
                    assert_eq!(matching[0].attributes, attributes);
                    assert_eq!(
                        matching[0].obligation_ids,
                        vec![scenario.row().id().to_string()]
                    );
                    assert!(scenario.has_reference());

                    if matches!(scenario.result_dtype(), "i64" | "u8") {
                        assert_eq!(scenario.configs().len(), 1);
                    }

                    assert_eq!(
                        scenario.result_dtype(),
                        if family == "div_scalar" && matches!(dtype, "i64" | "u8") {
                            "f32"
                        } else {
                            dtype
                        }
                    );
                }
            }
        }
    }
}
