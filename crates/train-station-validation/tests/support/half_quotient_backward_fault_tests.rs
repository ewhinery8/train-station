//! Build, refusal and census fault sensitivity for finite rounded division.

use train_station::ErrorKind;
use train_station_validation::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingScope, TimingTicket,
};
use train_station_validation::{ValidationError, ValidationErrorKind};

use super::tests::agrees;
use super::{BackwardBuild, BackwardOutcome, detached_refusal, half_rows, plain_rows};

#[test]
fn div_trunc_backward_f64_seed_wire_rejects_the_old_f32_width() {
    let row = plain_rows()
        .into_iter()
        .find(|row| row.request.case_id() == "div_trunc-bwd-f64-vv-varied-n17-t1-w1")
        .unwrap();
    assert!(agrees(&row));
    assert_eq!(row.seeded.seed().unwrap().shape(), [17]);
    assert_eq!(
        row.seeded.seed().unwrap().bytes(),
        1.0f64.to_le_bytes().repeat(17)
    );
    let mut fault = row.clone();
    fault.seeded = row.seeded.clone().with_seed(EncodedTensor::new(
        vec![17],
        1.0f32.to_le_bytes().repeat(17),
    ));
    assert!(!agrees(&fault));
    assert_eq!(fault.request, row.request);
    assert_eq!(fault.output, row.output);
    assert_eq!(fault.gradients, row.gradients);
}

#[test]
fn div_trunc_backward_expectations_keep_detached_historical_and_corrected_distinct() {
    let rows = half_rows();
    let mut promoted = 0;
    for row in &rows {
        for build in [BackwardBuild::Detached, BackwardBuild::PreSwitch] {
            assert_eq!(row.outcome(build), BackwardOutcome::Refused);
            assert_ne!(
                row.outcome(build),
                BackwardOutcome::Published {
                    bytes: row.published_bytes()
                }
            );
        }
        for build in [BackwardBuild::Corrected, BackwardBuild::Native] {
            assert_eq!(row.forward(build), (row.output_dtype.as_str(), &row.output));
            assert_eq!(
                row.outcome(build),
                BackwardOutcome::Published {
                    bytes: row.published_bytes()
                }
            );
        }
        if let Some(output) = &row.historical {
            promoted += 1;
            assert_eq!(row.forward(BackwardBuild::PreSwitch), ("f32", output));
            assert_ne!(
                row.forward(BackwardBuild::PreSwitch),
                row.forward(BackwardBuild::Detached)
            );
        }
    }
    assert_eq!(promoted, 64);
    let error =
        ValidationError::operation(ErrorKind::Gradient, "backward requires a tracked tensor");
    assert!(detached_refusal(&error));
    for fault in [
        ValidationError::new(ValidationErrorKind::Setup, error.message()),
        ValidationError::operation(ErrorKind::Dtype, error.message()),
        ValidationError::operation(ErrorKind::Gradient, "wrong refusal"),
        error.clone().with_mutation_atomic(false),
    ] {
        assert!(!detached_refusal(&fault));
    }
}

#[test]
fn div_trunc_backward_census_rejects_seed_gradient_shape_bytes_and_slot_faults() {
    let row = half_rows()
        .into_iter()
        .find(|row| row.request.case_id() == "div_trunc-bwd-f16-f16v-f64z-Mixed-n17-t1-w1")
        .unwrap();
    assert!(agrees(&row));
    let mut fault = row.clone();
    fault.request = row
        .request
        .clone()
        .with_timing(row.request.timing().unwrap().with_tracking(3));
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.request = row.request.clone().with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 128, 4)
            .with_warmup(8)
            .with_tracking(1)
            .with_shape((1, [17, 1, 1]), (0, [1; 3])),
    );
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.seed = EncodedTensor::new(vec![17], vec![0; 34]);
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.gradients[0] = None;
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.gradients[0] = Some(EncodedTensor::new(vec![], vec![0; 2]));
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.gradients[0] = Some(EncodedTensor::new(vec![17], vec![0x80; 34]));
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.gradients[1] = Some(EncodedTensor::new(vec![], vec![0; 8]));
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.operand_dtypes[0] = "f32".into();
    assert!(!agrees(&fault));
    let mut fault = row.clone();
    fault.seeded = CaseRequest::new(
        row.seeded.case_id(),
        ("div_trunc", "1.0.0"),
        (vec![], row.seeded.fixture().to_vec()),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(vec![17], vec![0; 68]));
    assert!(!agrees(&fault));
}
