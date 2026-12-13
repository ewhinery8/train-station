use super::{bootstrap, bootstrap_upper, paired_repeat_ratios, percentile};
use crate::benchmark::timing::BlockRow;
use crate::worker::TimingPattern;

fn block(repeat_index: u64, block_index: u64) -> BlockRow {
    BlockRow {
        profile: "release-cpu".into(),
        warmup: 0,
        calibration: Vec::new(),
        case_id: "case".into(),
        operation: "add".into(),
        scope: "forward_warm".into(),
        class_name: "tiny".into(),
        shape_class: "tiny".into(),
        inputs: vec![],
        boolean: false,
        tracking: 0,
        pattern: TimingPattern::Repeated,
        attributes: Vec::new(),
        path_ids: vec![],
        workers: 1,
        team_size: 1,
        candidate_budget: 1,
        reference_budget: Some(1),
        reference_admission: None,
        uniform_workers: Some(1),
        repeat_index,
        block_index,
        ab_order: "candidate_reference",
        iterations: 1,
        wall_ns: 10.0,
        kernel_ns: 10.0,
        overhead_ns: 0.0,
        status: "pass".into(),
        reason: None,
        flops: 0,
        logical_bytes: 0,
        issued_bytes: 0,
        cache_bytes: 0,
        dram_bytes: 0,
        assumption: String::new(),
        intensity: 0.0,
        attainable: 0.0,
        attainable_unit: String::new(),
        fraction: 0.0,
        memory_level: String::new(),
        bandwidth_known: false,
        peak_known: false,
        efficient: false,
        scaling: None,
        oracle_eligible: true,
        oracle_reason: String::new(),
        speed_eligible: true,
        speed_reason: String::new(),
        reference_ns_per_call: Some(20.0),
        reference_wall_ns: Some(20),
        reference_iterations: Some(1),
        record_id: format!("{repeat_index}-{block_index}"),
    }
}

#[test]
fn paired_ratios_keep_complete_repeats_and_veto_a_failed_block() {
    let mut blocks: Vec<BlockRow> = (0..5)
        .flat_map(|repeat| (0..2).map(move |index| block(repeat, index)))
        .collect();
    let refs: Vec<&BlockRow> = blocks.iter().collect();
    assert_eq!(paired_repeat_ratios(&refs, (5, 2)), Some(vec![2.0; 5]));
    assert!(paired_repeat_ratios(&refs[..8], (5, 2)).is_none());
    assert!(paired_repeat_ratios(&refs[..9], (5, 2)).is_none());

    blocks[9].status = "fail".into();
    let refs: Vec<&BlockRow> = blocks.iter().collect();
    assert!(paired_repeat_ratios(&refs, (5, 2)).is_none());
    assert_eq!(
        super::repeat_medians(&blocks, "case", "forward_warm"),
        vec![10.0; 5]
    );

    blocks[9].status = "pass".into();
    blocks[9].reference_ns_per_call = None;
    let refs: Vec<&BlockRow> = blocks.iter().collect();
    assert!(paired_repeat_ratios(&refs, (5, 2)).is_none());

    blocks[9].reference_ns_per_call = Some(20.0);
    blocks[9].reference_iterations = Some(2);
    let refs: Vec<&BlockRow> = blocks.iter().collect();
    assert!(paired_repeat_ratios(&refs, (5, 2)).is_none());
}

#[test]
fn frozen_comparisons_keep_python_identity_and_share_the_paired_rejection_gate() {
    let mut rows: Vec<BlockRow> = (0..5)
        .flat_map(|repeat| (0..10).map(move |index| block(repeat, index)))
        .collect();

    for engine in ["libtorch", "pytorch-python-eager"] {
        let result = crate::benchmark::payload::comparison_statistics(
            &rows,
            (engine, "descriptor"),
            (5, 10),
        )
        .unwrap();

        let comparison = &result
            .as_object()
            .unwrap()
            .get("comparisons")
            .unwrap()
            .as_array()
            .unwrap()[0];

        assert_eq!(
            comparison
                .as_object()
                .unwrap()
                .get("reference_engine")
                .unwrap()
                .as_str(),
            Some(engine)
        );
        assert_eq!(
            comparison
                .as_object()
                .unwrap()
                .get("eligibility")
                .unwrap()
                .as_str(),
            Some("eligible")
        );
        assert!(
            comparison
                .as_object()
                .unwrap()
                .get("confidence_interval")
                .unwrap()
                .as_object()
                .is_some()
        );
    }

    rows[49].status = "fail".into();
    let result = crate::benchmark::payload::comparison_statistics(
        &rows,
        ("pytorch-python-eager", "descriptor"),
        (5, 10),
    )
    .unwrap();

    let comparison = &result
        .as_object()
        .unwrap()
        .get("comparisons")
        .unwrap()
        .as_array()
        .unwrap()[0];

    assert_eq!(
        comparison
            .as_object()
            .unwrap()
            .get("eligibility")
            .unwrap()
            .as_str(),
        Some("ineligible")
    );
    assert_eq!(
        comparison.as_object().unwrap().get("speedup"),
        Some(&crate::report::JsonValue::Null)
    );
}

#[test]
fn bootstrap_keeps_every_repeat_including_outliers() {
    let samples = [1.0, 1.0, 1.0, 1.0, 100.0];
    assert_eq!(samples.len(), 5);

    let (q1, median, q3, lower) = bootstrap(&samples, 0x5353, 64);
    let upper = bootstrap_upper(&samples, 0x5353, 64);

    assert!(median < 50.0);
    assert!(q1 <= median && median <= q3);
    assert!(lower <= upper);
    assert!((percentile(&samples, 0.5) - median).abs() < 1e-9);
    assert_eq!(samples.len(), 5);
}

#[test]
fn scaling_uses_uniform_selected_admission_and_rejects_mixed_or_unknown_teams() {
    let mut serial = block(0, 0);
    serial.case_id = "example-serial".into();
    serial.wall_ns = 80.0;

    let mut pooled = block(0, 0);
    pooled.case_id = "example-pooled".into();
    pooled.workers = 24;
    pooled.candidate_budget = 24;
    pooled.team_size = 4;
    pooled.uniform_workers = Some(4);
    pooled.wall_ns = 20.0;

    let mut rows = vec![serial, pooled];
    super::fill_scaling(&mut rows);
    assert_eq!(rows[0].scaling, Some(1.0));

    for workers in [None, Some(2)] {
        let mut other = block(0, 1);
        other.case_id = "example-pooled".into();
        other.workers = 24;
        other.uniform_workers = workers;
        rows.push(other);

        super::fill_scaling(&mut rows);
        assert!(rows.iter().all(|row| row.scaling.is_none()));
        rows.pop();
    }
}
