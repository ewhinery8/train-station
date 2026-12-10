use crate::ops::gather::tests::dtype::{
    Selection, all_values, gradients, half_and_empty_gradients, rejected_indices,
};

#[test]
fn all_value_dtypes_preserve_encodings_with_both_index_widths() {
    all_values(Selection::IndexSelect);
}

#[test]
fn all_floating_vjps_keep_primal_precision_and_column_order() {
    gradients(Selection::IndexSelect);
}

#[test]
fn masks_are_rejected_as_indices_even_when_empty() {
    rejected_indices(Selection::IndexSelect);
}

#[test]
fn half_vjps_round_once_and_empty_indices_produce_zero_gradients() {
    half_and_empty_gradients(Selection::IndexSelect);
}

fn half_vector_gradient<E: crate::dtype::Element + From<f32> + PartialEq + std::fmt::Debug>(
    magnitude: f32,
) {
    for index in [
        crate::Tensor::from_slice(&[0i32; 3]).unwrap(),
        crate::Tensor::from_slice(&[0i64; 3]).unwrap(),
    ] {
        let source = crate::Tensor::from_slice(&[E::from(0.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = [magnitude, 1.0, -magnitude].map(E::from);

        source
            .index_select(0, &index)
            .unwrap()
            .backward_with(crate::BackwardOptions {
                seed: Some(crate::Tensor::from_slice(&seed).unwrap()),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            source.grad().unwrap().to_vec::<E>().unwrap(),
            [E::from(1.0)]
        );
    }
}

#[test]
fn half_vector_vjps_accumulate_before_narrowing_for_both_index_widths() {
    // The vector path accumulates in a wide type, although ATen index_add narrows each addition.
    half_vector_gradient::<crate::dtype::F16>(2048.0);
    half_vector_gradient::<crate::dtype::Bf16>(256.0);
}

#[test]
fn backward_checks_indices_even_with_an_empty_cotangent() {
    for index in [
        crate::Tensor::from_slice(&[-1i32]).unwrap(),
        crate::Tensor::from_slice(&[-1i64]).unwrap(),
    ] {
        let source = crate::Tensor::from_iter(std::iter::empty::<f64>(), &[2, 0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = source.index_select(0, &index).unwrap();
        let seed = crate::Tensor::from_iter(std::iter::empty::<f64>(), &[1, 0]).unwrap();

        let error = output
            .backward_with(crate::BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap_err();

        assert_eq!(error.kind(), crate::ErrorKind::Index);
        assert!(source.grad().is_none());
    }
}
