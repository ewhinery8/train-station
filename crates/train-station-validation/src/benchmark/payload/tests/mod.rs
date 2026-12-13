//! Tests for the timing payload, with the block-row builder the payload tests share.

use super::*;

pub(super) fn block() -> BlockRow {
    BlockRow {
        profile: "release-cpu".into(),
        warmup: 0,
        calibration: Vec::new(),
        case_id: "add-tiny-serial".into(),
        operation: "add".into(),
        scope: "forward_warm".into(),
        class_name: "tiny".into(),
        shape_class: "contiguous-same".into(),
        inputs: vec![(1, [8, 1, 1]), (1, [8, 1, 1])],
        boolean: false,
        tracking: 0,
        pattern: crate::worker::TimingPattern::Repeated,
        attributes: Vec::new(),
        path_ids: vec!["add_cpu_scalar".into()],
        workers: 1,
        team_size: 1,
        candidate_budget: 1,
        reference_budget: Some(1),
        reference_admission: None,
        uniform_workers: Some(1),
        repeat_index: 0,
        block_index: 0,
        ab_order: "candidate_reference",
        iterations: 1,
        wall_ns: 100.0,
        kernel_ns: 100.0,
        overhead_ns: 0.0,
        status: "pass".into(),
        reason: None,
        flops: 8,
        logical_bytes: 96,
        issued_bytes: 96,
        cache_bytes: 96,
        dram_bytes: 0,
        assumption: "synthetic".into(),
        intensity: 0.1,
        attainable: 1.0,
        attainable_unit: "flops_per_second".into(),
        fraction: 0.1,
        memory_level: "dispatch_floor".into(),
        bandwidth_known: false,
        peak_known: false,
        efficient: false,
        scaling: None,
        oracle_eligible: true,
        oracle_reason: "present".into(),
        speed_eligible: true,
        speed_reason: "eligible".into(),
        reference_ns_per_call: Some(200.0),
        reference_wall_ns: Some(200),
        reference_iterations: Some(1),
        record_id: "sample-0".into(),
    }
}

#[test]
fn terminal_timing_summary_is_fail_closed_for_failed_or_missing_blocks() {
    let row = block();
    let evidence = JsonValue::Null;

    let complete = summary_payload(
        std::slice::from_ref(&row),
        (&evidence, &evidence),
        ((1, 1, 1), None),
    )
    .unwrap();

    assert_eq!(
        complete
            .as_object()
            .unwrap()
            .get("completion")
            .unwrap()
            .as_str(),
        Some("complete")
    );
    assert_eq!(
        complete
            .as_object()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str(),
        Some("pass")
    );

    let mut row = row;
    row.status = "fail".into();
    row.reason = Some("calibration failure".into());

    let failed = summary_payload(
        std::slice::from_ref(&row),
        (&evidence, &evidence),
        ((1, 1, 1), None),
    )
    .unwrap();

    assert_eq!(
        failed
            .as_object()
            .unwrap()
            .get("completion")
            .unwrap()
            .as_str(),
        Some("incomplete")
    );
    assert_eq!(
        failed.as_object().unwrap().get("status").unwrap().as_str(),
        Some("fail")
    );
    assert_eq!(
        failed
            .as_object()
            .unwrap()
            .get("performance_comparisons")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .as_object()
            .unwrap()
            .get("eligibility")
            .unwrap()
            .as_str(),
        Some("ineligible")
    );

    let error = ValidationError::new(crate::ValidationErrorKind::Process, "truncated frame");
    let missing = summary_payload(&[], (&evidence, &evidence), ((1, 1, 1), Some(&error))).unwrap();

    assert_eq!(
        missing
            .as_object()
            .unwrap()
            .get("completion")
            .unwrap()
            .as_str(),
        Some("incomplete")
    );
    assert_eq!(
        missing.as_object().unwrap().get("status").unwrap().as_str(),
        Some("harness_error")
    );
}
