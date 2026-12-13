use super::*;

#[test]
fn dispatch_apply_roundtrip() {
    echo_runtime().enter(|| {
        let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).expect("input");
        let output = input.apply(Echo).expect("apply");
        assert!(!output.value().is_ready());
        assert_eq!(output.device().identity(), input.device().identity());
        assert_eq!(output.to_vec::<f32>().expect("to_vec"), [1.0, 2.0, 3.0]);
        assert!(output.value().is_ready());
        output.eval().expect("idempotent");
        assert_eq!(output.to_vec::<f32>().expect("again"), [1.0, 2.0, 3.0]);
    });
}
