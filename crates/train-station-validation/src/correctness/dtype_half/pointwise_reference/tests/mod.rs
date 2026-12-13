use super::outcome;
use crate::correctness::CheckStatus;
use crate::worker::EncodedTensor;

#[test]
fn pointwise_bf16_relative_metric_overflow_keeps_the_failure_and_omits_metrics() {
    let candidate = [EncodedTensor::new(
        vec![1],
        0x7f7fu16.to_le_bytes().to_vec(),
    )];
    let reference = [EncodedTensor::new(vec![1], vec![0, 0])];

    let score = outcome(
        Some("native value outside source envelope".into()),
        (&candidate, &reference),
        true,
    );

    assert_eq!(score.status(), CheckStatus::Fail);
    assert!(score.metrics().is_none());
    assert!(
        score
            .reason()
            .unwrap()
            .contains("raw_metrics=nonfinite-omitted")
    );
}
