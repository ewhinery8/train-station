use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn integral_promotion_refusal_names_operation_and_both_dtypes() {
    for (left, right) in [
        (
            Tensor::from_slice(&[1i32]).unwrap(),
            Tensor::from_slice(&[1.0f32]).unwrap(),
        ),
        (
            Tensor::from_slice(&[1.0f32]).unwrap(),
            Tensor::from_slice(&[1.0f64]).unwrap(),
        ),
    ] {
        let error = left
            .bitwise_and(&right)
            .expect_err("explicit cast required");
        assert_eq!(error.kind(), ErrorKind::Dtype);
        for text in [
            "bitwise_and",
            left.dtype().name(),
            right.dtype().name(),
            "explicit cast",
        ] {
            assert!(error.message().contains(text), "{error}: missing {text}");
        }
    }
}
