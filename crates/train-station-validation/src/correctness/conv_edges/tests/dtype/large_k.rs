use crate::correctness::conv_edges::{dtypes, typed_oracle};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn native_large_k_fold_forms_are_independent_whole_tensors_and_fault_sensitive() {
    let case = crate::correctness::conv::cases("conv1d")
        .unwrap()
        .into_iter()
        .find(|case| case.case_id == "bf16-conv1d-large_k-1")
        .unwrap();

    let targets = typed_oracle::targets(&case).unwrap();
    assert!(typed_oracle::native_layout_divergence(&case));
    let (_, canonical) = super::candidate(&case, &targets);
    assert!(typed_oracle::gradients_accept(&case, &canonical, &targets));

    let (exact, forms) = typed_oracle::large_k_patterns();
    assert_eq!(exact.len(), 1161);
    for (&numerator, &target) in exact.iter().zip(&targets.gradients[0].values) {
        assert_eq!(f64::from(numerator) / 256.0, target);
    }
    assert_eq!(
        forms[0]
            .iter()
            .zip(&forms[1])
            .filter(|(left, right)| left != right)
            .count(),
        154
    );

    let replace = |words: &[u16]| {
        let mut result = canonical.clone();
        result[0] = GradSlot::Defined(EncodedTensor::new(
            vec![1, 129, 9],
            words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        ));
        result
    };

    for form in &forms {
        assert_eq!(form.len(), 1161);
        let native = replace(form);
        assert!(!typed_oracle::gradients_accept(&case, &native, &targets));
        assert!(typed_oracle::native_gradients_accept(
            &case, &native, &targets
        ));
    }

    let mut mixed = forms[0].clone();
    let changed = forms[0]
        .iter()
        .zip(&forms[1])
        .position(|(left, right)| left != right)
        .unwrap();
    mixed[changed] = forms[1][changed];
    assert!(!typed_oracle::native_gradients_accept(
        &case,
        &replace(&mixed),
        &targets
    ));

    let mut wrong = forms[0].clone();
    wrong[0] = 0x4280;
    assert!(!typed_oracle::native_gradients_accept(
        &case,
        &replace(&wrong),
        &targets
    ));

    let native = replace(&forms[0]);
    for ordinal in 0..native.len() {
        let mut fault = native.clone();
        let GradSlot::Defined(tensor) = &native[ordinal] else {
            panic!("gradient")
        };
        let mut bytes = tensor.bytes().to_vec();
        bytes[..2].copy_from_slice(&dtypes::encode("bf16", &[64.0]));
        fault[ordinal] = GradSlot::Defined(EncodedTensor::new(tensor.shape().to_vec(), bytes));

        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
        fault[ordinal] = GradSlot::Unused;
        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
        fault[ordinal] = GradSlot::Defined(EncodedTensor::new(vec![999], tensor.bytes().to_vec()));
        assert!(!typed_oracle::native_gradients_accept(
            &case, &fault, &targets
        ));
    }

    let mut foreign = case.clone();
    foreign.case_id = "bf16-conv1d-grouped_bias-1".into();
    assert!(!typed_oracle::native_layout_divergence(&foreign));
    assert!(!typed_oracle::native_gradients_accept(
        &foreign, &native, &targets
    ));
    foreign = case.clone();
    foreign.seed.as_mut().unwrap()[0] += 0.0625;
    assert!(!typed_oracle::native_layout_divergence(&foreign));
    foreign = case.clone();
    foreign.attributes[0] = 2;
    assert!(!typed_oracle::native_layout_divergence(&foreign));
    foreign = case.clone();
    let mut bases = foreign.fixture.bases().to_vec();
    let mut bytes = bases[0].bytes().to_vec();
    bytes[0] ^= 1;
    bases[0] = crate::StorageBase::typed(bases[0].id(), "bf16", (bases[0].shape().to_vec(), bytes));
    foreign.fixture = crate::Fixture::new(bases, foreign.fixture.tensors().to_vec());
    assert!(!typed_oracle::native_layout_divergence(&foreign));
}
