use super::{
    DOMAIN, LaneLocal, exhaustive_forced, finish_reports, note_bits, require_host, worker_lane,
};

#[test]
fn fused_reports_are_distinct_and_partial_chunks_stay_incomplete() {
    if require_host().is_err() {
        assert!(exhaustive_forced("clamp", 1).is_err());
        return;
    }
    for family in ["clamp", "leaky_relu", "gelu"] {
        let tally = worker_lane(family, 0, 1, 4097).unwrap();
        let reports = finish_reports(family, &tally, [0; 3]);
        assert_eq!(reports.len(), 6);

        for (index, report) in reports.iter().enumerate() {
            assert_eq!(report.tested_count, 4097);
            assert_eq!(report.shard_count, 1);
            assert_eq!(report.bitwise_mismatch_count, 0);
            assert!(!report.complete);
            assert_eq!(report.isa.ends_with("_fused"), index >= 3);
            assert_eq!(report.kernel == "interpreted_tile", index >= 3);
        }
    }
}

#[test]
fn a_fused_bit_fault_cannot_inherit_direct_accuracy() {
    let mut tally: Vec<_> = (0..6).map(|_| LaneLocal::new()).collect();

    for lane in &mut tally {
        lane.tested = DOMAIN;
    }

    let clean = finish_reports("clamp", &tally, [0; 3]);
    assert!(clean.iter().all(|report| report.complete));

    note_bits(&[0.0], &[-0.0], &[0.0], &mut tally[3]);
    let faulty = finish_reports("clamp", &tally, [0; 3]);
    assert!(!faulty[3].complete);
    assert_eq!(faulty[3].bitwise_mismatch_count, 1);
    assert_eq!(faulty[3].bitwise_examples, [0]);

    assert!(
        faulty
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != 3)
            .all(|(_, report)| report.complete)
    );

    note_bits(&[0.0], &[-0.0], &[0.0], &mut tally[0]);
    let broken_direct = finish_reports("clamp", &tally, [0; 3]);
    assert!(broken_direct[3..].iter().all(|report| !report.complete));
}
