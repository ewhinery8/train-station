/// Report-classification demo: only hardware-deferred inconclusive
/// may defer without blocking this host; real fails and missing recipes block.
fn classify(status: &str, reason: Option<&str>) -> &'static str {
    match status {
        "pass" => "pass",
        "inconclusive" if reason.is_some_and(|text| text.contains("hardware-deferred")) => {
            "hardware-deferred"
        }
        "fail" => "fail",
        "inconclusive" => "missing-or-failed",
        _ => "fail",
    }
}

#[test]
fn report_classification_separates_deferral_failure_and_gap() {
    assert_eq!(
        classify(
            "inconclusive",
            Some("hardware-deferred: forced kernel requires CPU features")
        ),
        "hardware-deferred"
    );
    assert_eq!(classify("fail", Some("value mismatch")), "fail");
    assert_eq!(
        classify("inconclusive", Some("missing supported-path recipe")),
        "missing-or-failed"
    );
}
