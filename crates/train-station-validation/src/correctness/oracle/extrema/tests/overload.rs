//! The overload oracles: paired outputs, scatter and tie-sharing gradients, and fault rejection.

use super::super::{
    CheckStatus, compare_outputs, encode_values, expected_outputs, family, value, width,
};
use crate::correctness::SeedCase;
use crate::correctness::seed_families::extrema_typed_cases;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{OperationContract, ValidationOperation};

#[test]
fn full_zero_native_model_keeps_both_zero_sign_assertions_and_frozen_inputs() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        for operation in ["min_all", "max_all"] {
            let original = case(operation, dtype, "signed_zero", 0);
            let (candidate, _) = expected_outputs(&original).unwrap();
            let native = super::super::native_full_outputs(&original).unwrap();
            assert_eq!(native.len(), 1);
            assert!(native[0].shape().is_empty());
            assert!(native[0].bytes().iter().all(|&byte| byte == 0));
            assert_eq!(
                compare_outputs(&candidate, &native, &[dtype]).status(),
                CheckStatus::Fail
            );
            assert_eq!(
                compare_outputs(&native, &candidate, &[dtype]).status(),
                CheckStatus::Fail
            );
            assert_eq!(
                compare_outputs(&native, &native, &[dtype]).status(),
                CheckStatus::Pass
            );

            for value in [1.0, f64::INFINITY, f64::NAN] {
                let fault = EncodedTensor::new(Vec::new(), encode_values(&[value], dtype));
                assert_eq!(
                    compare_outputs(&[fault], &native, &[dtype]).status(),
                    CheckStatus::Fail
                );
            }

            let wrong_shape = EncodedTensor::new(vec![1], native[0].bytes().to_vec());
            assert_eq!(
                compare_outputs(&[wrong_shape], &native, &[dtype]).status(),
                CheckStatus::Fail
            );

            let mut altered = original.clone();
            altered.fixture = case(operation, dtype, "precision", 0).fixture;
            assert!(super::super::native_full_outputs(&altered).is_none());
            altered = original.clone();
            altered.attributes.push(0);
            assert!(super::super::native_full_outputs(&altered).is_none());
            altered = original.clone();
            altered.derivative_order = 1;
            assert!(super::super::native_full_outputs(&altered).is_none());
        }
    }
}

fn case(operation: &str, dtype: &'static str, scenario: &str, order: u32) -> SeedCase {
    let contract: OperationContract = match operation {
        "min_dim" => crate::contract::MinDimValidation::contract(),
        "max_dim" => crate::contract::MaxDimValidation::contract(),
        "min_all" => crate::contract::MinAllValidation::contract(),
        _ => crate::contract::MaxAllValidation::contract(),
    };

    let family = if dtype == "f32" {
        operation.to_string()
    } else {
        format!("{operation}_{dtype}")
    };

    extrema_typed_cases(contract, (operation, &family, dtype))
        .into_iter()
        .find(|case| case.scenario == scenario && case.derivative_order == order)
        .unwrap()
}

fn gradient(case: &SeedCase) -> Vec<f64> {
    let (_, grads) = expected_outputs(case).unwrap();
    let GradSlot::Defined(gradient) = &grads[0] else {
        panic!("requested gradient");
    };

    let dtype = family(&case.family).unwrap().1;
    gradient
        .bytes()
        .chunks_exact(width(dtype))
        .map(|element| value(element, dtype))
        .collect()
}

#[test]
fn families_name_f32_without_a_suffix_and_leave_the_float_selectors_alone() {
    assert_eq!(family("min_dim"), Some(("min_dim", "f32")));
    assert_eq!(family("max_all"), Some(("max_all", "f32")));
    assert_eq!(family("min_all_bf16"), Some(("min_all", "bf16")));
    assert_eq!(family("max_dim_f64"), Some(("max_dim", "f64")));
    assert_eq!(family("argmin_f16"), Some(("argmin", "f16")));

    for name in ["min", "argmax", "min_int", "min_dim_int", "min_dim_i32"] {
        assert_eq!(family(name), None, "{name}");
    }
}

#[test]
fn paired_expectations_publish_values_then_native_indices_and_reject_faults() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        for operation in ["min_dim", "max_dim"] {
            let case = case(operation, dtype, "duplicates", 0);
            let (outputs, _) = expected_outputs(&case).unwrap();
            assert_eq!(outputs.len(), 2, "{operation} {dtype}");
            assert_eq!(outputs[0].shape(), outputs[1].shape());

            // Rows hold -2 at 0 and 7 and 3 at 8 and 16: the first winner of each tie wins.
            let winner = if operation == "min_dim" { 0_i64 } else { 8 };
            let (chunks, _) = outputs[1].bytes().as_chunks::<8>();
            let indices: Vec<i64> = chunks
                .iter()
                .map(|bytes| i64::from_le_bytes(*bytes))
                .collect();
            assert_eq!(indices, [winner; 3]);

            let dtypes = [dtype, "i64"];
            assert_eq!(
                compare_outputs(&outputs, &outputs, &dtypes).status(),
                CheckStatus::Pass
            );

            let mut bytes = outputs[1].bytes().to_vec();
            bytes[0] ^= 1;
            let faulty = [
                outputs[0].clone(),
                EncodedTensor::new(outputs[1].shape().to_vec(), bytes),
            ];

            assert_eq!(
                compare_outputs(&faulty, &outputs, &dtypes).status(),
                CheckStatus::Fail
            );
        }
    }
}

#[test]
fn dimension_extrema_scatter_the_whole_seed_to_the_first_winner() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        let mut case = case("min_dim", dtype, "duplicates", 1);
        case.seed_wide = Some(vec![0.375, -0.75, 1.125]);
        let gradient = gradient(&case);

        for (row, seed) in [0.375, -0.75, 1.125].into_iter().enumerate() {
            let cells = &gradient[row * 17..(row + 1) * 17];
            assert_eq!(cells[0], seed, "{dtype} row {row}");
            assert!(
                cells[1..].iter().all(|cell| cell.to_bits() == 0),
                "{dtype} row {row}: every other cell is +0"
            );
        }
    }
}

#[test]
fn full_extrema_share_the_seed_over_equal_values_and_write_positive_zero_elsewhere() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        let case = case("min_all", dtype, "duplicates", 1);
        // One output with seed -1.5; the minimum -2 sits twice in each of three rows.
        let gradient = gradient(&case);
        assert_eq!(gradient.len(), 51);

        for (index, cell) in gradient.iter().enumerate() {
            if matches!(index % 17, 0 | 7) {
                assert_eq!(*cell, -0.25, "{dtype} element {index}");
            } else {
                assert_eq!(
                    cell.to_bits(),
                    0,
                    "{dtype} element {index}: +0 despite a negative seed"
                );
            }
        }
    }
}

#[test]
fn full_extrema_tie_every_nan_when_the_result_is_nan() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        let gradient = gradient(&case("max_all", dtype, "all_nan", 1));
        assert!(
            gradient.iter().all(|cell| *cell != 0.0 && !cell.is_nan()),
            "{dtype}"
        );
        assert!(
            gradient.windows(2).all(|pair| pair[0] == pair[1]),
            "{dtype}"
        );
    }
}

#[test]
fn full_forward_expectation_has_one_element_and_no_indices() {
    for dtype in ["f32", "f64", "f16", "bf16"] {
        let (outputs, _) = expected_outputs(&case("max_all", dtype, "width_3", 0)).unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].shape().is_empty());
        assert_eq!(outputs[0].bytes().len(), width(dtype));

        // Row-major values ((index * 7 % 19) - 9) / 4 over a 3 x 3 input peak at 2.25.
        assert_eq!(outputs[0].bytes(), encode_values(&[2.25], dtype));
    }
}
