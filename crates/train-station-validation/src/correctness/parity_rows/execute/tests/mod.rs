use super::{ReferenceObservation, reference_observation, scenarios};
use crate::ValidationErrorKind;
use crate::worker::WorkerOutcome;

#[test]
fn integer_dilation_refusals_require_the_pinned_operation_kind_dtype_and_geometry() {
    for family in ["conv1d", "conv2d"] {
        for scenario in scenarios(family) {
            let Some(dtype) = scenario.native_refusal() else {
                continue;
            };

            let message = format!("\"slow_conv_dilated<>\" not implemented for {dtype}");
            let failure = |kind, operation_kind, message| WorkerOutcome::Failure {
                kind,
                operation_kind,
                message,
                mutation_atomic: true,
            };

            assert!(matches!(
                reference_observation(
                    &scenario,
                    failure(
                        ValidationErrorKind::Operation,
                        Some(train_station::ErrorKind::Shape),
                        message.clone()
                    )
                )
                .unwrap(),
                ReferenceObservation::Refusal(_)
            ));

            for wrong in [
                failure(
                    ValidationErrorKind::Setup,
                    Some(train_station::ErrorKind::Shape),
                    message.clone(),
                ),
                failure(
                    ValidationErrorKind::Operation,
                    Some(train_station::ErrorKind::Dtype),
                    message.clone(),
                ),
                failure(
                    ValidationErrorKind::Operation,
                    Some(train_station::ErrorKind::Shape),
                    message.replace(dtype, "'Long'"),
                ),
                failure(
                    ValidationErrorKind::Operation,
                    Some(train_station::ErrorKind::Shape),
                    "unrelated native failure".into(),
                ),
                WorkerOutcome::Outputs(vec![scenario.expected()]),
            ] {
                assert!(reference_observation(&scenario, wrong).is_err());
            }

            let mut other = scenario.clone();
            other.fixture_name = "shape_stride";
            assert!(other.native_refusal().is_none());
            other = scenario.clone();
            other.dtype = "i64";
            assert!(other.native_refusal().is_none());
        }
    }
}
