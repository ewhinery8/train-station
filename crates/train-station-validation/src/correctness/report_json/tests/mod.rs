use super::*;
use crate::{Fixture, TensorIdentity, TensorLayout, ViewRecipe};

fn case(dtype: &str, strides: Vec<isize>) -> SeedCase {
    let mut case = super::super::cases::seed_cases_for("logical_not", false)
        .unwrap()
        .remove(0);
    case.fixture = Fixture::new(
        vec![
            StorageBase::typed("decoy", "f32", (vec![1], vec![0; 4])),
            StorageBase::typed(
                "actual",
                dtype,
                (vec![2, 3], vec![0; if dtype == "bool" { 6 } else { 24 }]),
            ),
        ],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: vec![2, 3],
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "actual".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    case.fixture.encode().unwrap();

    case
}

#[test]
fn packed_bool_report_resolves_storage_by_id_not_ordinal() {
    let values = tensor_json_values(&case("bool", vec![3, 1])).unwrap();
    let input = values[0].as_object().unwrap();
    assert_eq!(input.get("dtype").unwrap().as_str(), Some("bool"));
    assert_eq!(input.get("device").unwrap().as_str(), Some("cpu"));
    assert_eq!(input.get("base_id").unwrap().as_str(), Some("actual"));

    let strides: Vec<_> = input
        .get("byte_strides")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_number().unwrap().as_integer().unwrap())
        .collect();
    assert_eq!(strides, [3, 1]);

    assert_eq!(
        input
            .get("byte_offset")
            .unwrap()
            .as_number()
            .unwrap()
            .as_integer(),
        Some(0)
    );
}

#[test]
fn f32_report_retains_actual_storage_labels() {
    let values = tensor_json_values(&case("f32", vec![12, 4])).unwrap();
    let input = values[0].as_object().unwrap();
    assert_eq!(input.get("dtype").unwrap().as_str(), Some("f32"));
    assert_eq!(input.get("device").unwrap().as_str(), Some("cpu"));
    assert_eq!(input.get("base_id").unwrap().as_str(), Some("actual"));
}

#[test]
fn missing_storage_identity_fails_reporting_boundary() {
    let mut case = case("bool", vec![3, 1]);
    case.fixture = Fixture::new(Vec::new(), case.fixture.tensors().to_vec());

    let error = tensor_json_values(&case).unwrap_err();

    assert_eq!(error.kind(), ValidationErrorKind::Codec);
    assert!(error.message().contains("actual"));
}
