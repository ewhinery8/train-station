use super::{DECISION, applies, compare_outputs};
use crate::correctness::fused_training::cases;
use crate::correctness::{CheckStatus, ComparisonPolicy, SeedCase};
use crate::worker::EncodedTensor;

fn case(scenario: &str, order: u32) -> SeedCase {
    cases("scaled_dot_product_attention")
        .unwrap()
        .into_iter()
        .find(|case| {
            case.scenario == scenario && case.derivative_order == order && case.force_path.is_none()
        })
        .unwrap()
}

fn output(values: &[f32]) -> Vec<EncodedTensor> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    vec![EncodedTensor::new(vec![3, 4], bytes)]
}

#[test]
fn only_the_scenarios_libtorch_differs_in_are_classified() {
    assert!(applies(&case("masked_infinite_values", 0)));
    assert!(applies(&case("masked_infinite_values", 1)));
    assert!(applies(&case("float_mask_row_negative_infinity", 1)));
    assert!(!applies(&case("float_mask_row_negative_infinity", 0)));
    assert!(!applies(&case("all_masked", 1)));
}

#[test]
fn a_fully_excluded_row_is_positive_zero_where_libtorch_forms_nan() {
    let case = case("masked_infinite_values", 0);
    let libtorch: Vec<_> = (0..12)
        .map(|index| if index % 4 == 0 { f32::NAN } else { 0.0 })
        .collect();
    let compare = |candidate: &[f32], reference: &[f32]| {
        compare_outputs(
            &case,
            (&output(candidate), &output(reference)),
            ComparisonPolicy::F32_IEEE,
        )
    };

    assert_eq!(compare(&[0.0; 12], &libtorch).status(), CheckStatus::Pass);

    let mut negative = [0.0; 12];
    negative[5] = -0.0;
    assert_eq!(compare(&negative, &libtorch).status(), CheckStatus::Fail);

    let mut finite = libtorch.clone();
    finite[1] = 1.0;
    let refused = compare(&[0.0; 12], &finite);
    assert_eq!(refused.status(), CheckStatus::Fail);
    assert!(refused.reason().unwrap().starts_with(DECISION));
}
