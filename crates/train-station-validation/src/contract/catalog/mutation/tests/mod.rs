use super::{
    ConstructionWords, FillTypedValidation, FullTypedValidation, OnesTypedValidation,
    TypedConstant, ValidationOperation,
};

#[test]
fn typed_constant_wire_rejects_invalid_fields_and_preserves_all_dtype_outputs() {
    for scenario in crate::correctness::construction::constant_scenarios() {
        let attributes = TypedConstant::decode(&scenario.attributes()).unwrap();
        let inputs = scenario.fixture().import().unwrap();

        let output = match scenario.family {
            "ones" => OnesTypedValidation::candidate(&attributes, &inputs),
            "full" => FullTypedValidation::candidate(&attributes, &inputs),
            _ => FillTypedValidation::candidate(&attributes, &inputs),
        }
        .unwrap();

        assert_eq!(output[0].dtype().name(), scenario.dtype);
        let bytes = crate::worker::process::encode_tensor_bytes(&output[0]).unwrap();
        assert_eq!(bytes, scenario.expected().bytes());
    }

    for words in [
        [2, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [1, 18, 0, 0, 0, 0],
        [1, 1, 3, 0, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [1, 1, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 1],
        [1, u64::MAX, 0, 0, 0, 0],
    ] {
        assert!(TypedConstant::decode(&ConstructionWords(words).encode()).is_err());
    }

    for length in [0, 4, 47, 49] {
        assert!(TypedConstant::decode(&vec![0; length]).is_err());
    }

    let wrong_ones =
        TypedConstant::decode(&ConstructionWords([1, 1, 1, 0, 0, 0]).encode()).unwrap();
    assert!(OnesTypedValidation::candidate(&wrong_ones, &[]).is_err());
    let fill = TypedConstant::decode(&ConstructionWords([1, 4, 0, 0, 0, 0]).encode()).unwrap();
    let wrong_dtype = train_station::Tensor::zeros(&[1]).unwrap();
    assert!(FillTypedValidation::candidate(&fill, &[wrong_dtype]).is_err());
}
