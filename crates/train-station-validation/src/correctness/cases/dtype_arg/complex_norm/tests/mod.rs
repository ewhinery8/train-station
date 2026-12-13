use super::super::encode;
use crate::correctness::cases::dtype_arg::{close, close_grads, decode, scenarios};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn complex_norm_dtype_oracles_reject_lost_imaginary_values_and_vjps() {
    let mut checked = 0;
    for scenario in scenarios("norm_with_dtype").into_iter().filter(|scenario| {
        scenario.input.starts_with('c') && scenario.gradient && scenario.layout == "tail"
    }) {
        let expected = scenario.expected();
        assert_eq!(expected, [13.0; 3]);

        let without_imaginary = [3.0; 3];
        assert!(!close(
            scenario.result_dtype(),
            (&without_imaginary, &expected),
            0.0
        ));

        let gradients = scenario.gradients();
        assert!(close_grads(&scenario, &gradients, &gradients));
        let GradSlot::Defined(gradient) = &gradients[0] else {
            unreachable!()
        };

        let mut values = decode(scenario.input, gradient.bytes());
        assert_ne!(values[5], 0.0);
        values[5] = 0.0;

        let faulty = [GradSlot::Defined(EncodedTensor::new(
            gradient.shape().to_vec(),
            encode(scenario.input, &values),
        ))];
        assert!(!close_grads(&scenario, &faulty, &gradients));

        checked += 1;
    }

    assert_eq!(checked, 3);
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_norm_dtype_refuses_class_changes_and_complex_narrowing() {
    use super::super::DtypeArg;
    use crate::worker::{CaseRequest, ProtocolLimits};

    for (input, output) in [
        ("c64", "f32"),
        ("c64", "f64"),
        ("c128", "f64"),
        ("c128", "c64"),
        ("f32", "c64"),
        ("f32", "c128"),
    ] {
        let scenario = DtypeArg {
            operation: "norm",
            input,
            output,
            layout: "singleton",
            gradient: false,
        };

        let request = CaseRequest::new(
            scenario.name(),
            ("norm", "1.0.0"),
            (scenario.attributes(), scenario.fixture().encode().unwrap()),
        );

        let error = crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT)
            .expect_err("native norm must refuse invalid computation dtype");
        assert_eq!(error.kind(), crate::ValidationErrorKind::Operation);
        assert_eq!(
            error.operation_kind(),
            Some(train_station::ErrorKind::Dtype),
            "{input} to {output}: {error}"
        );
    }
}
