pub(super) mod overload;
pub(super) mod payload;

use super::{compare, compare_gradients, encode_values, expected, value, width};
use crate::correctness::seed_families::extrema_typed_cases;
use crate::correctness::{CheckStatus, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{OperationContract, ValidationOperation};

fn case(operation: &str, dtype: &'static str, scenario: &str, order: u32) -> SeedCase {
    let contract: OperationContract = match operation {
        "min" => crate::contract::MinValidation::contract(),
        "max" => crate::contract::MaxValidation::contract(),
        "argmin" => crate::contract::ArgMinValidation::contract(),
        _ => crate::contract::ArgMaxValidation::contract(),
    };

    extrema_typed_cases(
        contract,
        (operation, &format!("{operation}_{dtype}"), dtype),
    )
    .into_iter()
    .find(|case| case.scenario == scenario && case.derivative_order == order)
    .unwrap()
}

#[test]
fn exact_extrema_gate_rejects_value_sign_and_native_index_faults() {
    for dtype in ["f64", "f16", "bf16"] {
        for operation in ["min", "max", "argmin", "argmax"] {
            let case = case(operation, dtype, "precision", 0);
            let (truth, _) = expected(&case).unwrap();

            let output_dtype = if operation.starts_with("arg") {
                "i64"
            } else {
                dtype
            };

            assert_eq!(
                compare(
                    std::slice::from_ref(&truth),
                    std::slice::from_ref(&truth),
                    output_dtype
                )
                .status(),
                CheckStatus::Pass
            );

            let mut bytes = truth.bytes().to_vec();
            bytes[0] ^= 1;
            let faulty = EncodedTensor::new(truth.shape().to_vec(), bytes);

            assert_eq!(
                compare(&[faulty], std::slice::from_ref(&truth), output_dtype).status(),
                CheckStatus::Fail
            );
        }

        let (truth, _) = expected(&case("min", dtype, "signed_zero", 0)).unwrap();
        let faulty = EncodedTensor::new(truth.shape().to_vec(), encode_values(&[0.0; 3], dtype));
        assert_eq!(
            compare(&[faulty], &[truth], dtype).status(),
            CheckStatus::Fail
        );
    }
}

#[test]
fn extrema_gradient_splits_ties_and_rejects_first_winner_fault() {
    for dtype in ["f64", "f16", "bf16"] {
        for operation in ["min", "max"] {
            let mut case = case(operation, dtype, "duplicates", 1);
            case.seed_wide = Some(vec![0.375, -0.75, 1.125]);
            let (_, gradients) = expected(&case).unwrap();
            let GradSlot::Defined(gradient) = &gradients[0] else {
                panic!("requested gradient");
            };

            let selected = if operation == "min" { 0 } else { 8 };
            let element_width = width(dtype);

            assert_eq!(
                value(
                    &gradient.bytes()[selected * element_width..(selected + 1) * element_width],
                    dtype
                ),
                0.1875
            );

            let mut faulty = gradient.bytes().to_vec();
            faulty[selected * element_width..(selected + 1) * element_width]
                .copy_from_slice(&encode_values(&[0.375], dtype));

            let faulty = vec![GradSlot::Defined(EncodedTensor::new(
                gradient.shape().to_vec(),
                faulty,
            ))];

            assert_eq!(
                compare_gradients(&faulty, &gradients, dtype).status(),
                CheckStatus::Fail
            );
        }
    }
}

#[test]
fn extrema_nan_gradient_masks_after_division_and_view_gradients_keep_leaf_shape() {
    for dtype in ["f64", "f16", "bf16"] {
        let (_, gradients) = expected(&case("min", dtype, "all_nan", 1)).unwrap();
        let GradSlot::Defined(gradient) = &gradients[0] else {
            panic!("requested gradient");
        };

        assert!(
            gradient
                .bytes()
                .chunks_exact(width(dtype))
                .all(|bytes| value(bytes, dtype).is_nan())
        );

        let faulty = vec![GradSlot::Defined(EncodedTensor::new(
            gradient.shape().to_vec(),
            vec![0; gradient.bytes().len()],
        ))];

        assert_eq!(
            compare_gradients(&faulty, &gradients, dtype).status(),
            CheckStatus::Fail
        );

        for (scenario, shape) in [("offset", vec![17, 21]), ("transposed", vec![17, 19])] {
            let (_, gradients) = expected(&case("min", dtype, scenario, 1)).unwrap();
            let GradSlot::Defined(gradient) = &gradients[0] else {
                panic!("requested gradient");
            };
            assert_eq!(gradient.shape(), shape);
        }
    }
}

#[test]
fn f32_extrema_formula_preserves_negative_masked_zero_and_nan_classes() {
    let attributes = train_station::ReduceOptions::new([0isize], false).encode();

    let gradient = super::super::eval_reduce::reduce_vjp(
        "min",
        &[vec![1.0, 1.0, 2.0]],
        &[vec![3]],
        &[-0.75],
        &attributes,
    );

    assert_eq!(gradient[0][0], -0.375);
    assert_eq!(gradient[0][1], -0.375);
    assert_eq!(gradient[0][2].to_bits(), (-0.0f64).to_bits());

    let gradient = super::super::eval_reduce::reduce_vjp(
        "max",
        &[vec![f64::NAN, f64::NAN]],
        &[vec![2]],
        &[0.75],
        &attributes,
    );

    assert!(gradient[0].iter().all(|value| value.is_nan()));
}
