//! Tests for timing: pair order, dispatch floor, roofline ceilings and traffic estimates.

pub(super) mod equality;
pub(super) mod reporting;
pub(super) mod request_tests;

use super::{Observed, pair_order, peak_of, shape_roofline};
use crate::benchmark::probe::{Band, CacheSize, Peak, ProbeReport};

#[test]
fn paired_blocks_alternate_ab_and_ba_across_repeats() {
    assert_eq!(pair_order(0, 0, true), "candidate_reference");
    assert_eq!(pair_order(0, 1, true), "reference_candidate");
    assert_eq!(pair_order(1, 0, true), "reference_candidate");
    assert_eq!(pair_order(1, 1, true), "candidate_reference");
    assert_eq!(pair_order(1, 0, false), "candidate_only");
}

fn observed(isa: u8, team: u32) -> Observed {
    Observed {
        kernel_ns: 1_000,
        flops: 10_000,
        logical_bytes: 1_000_000,
        issued_bytes: 1_000_000,
        cache_bytes: 1_000_000,
        output_bytes: 1_000_000,
        write_only: false,
        boolean: false,
        iterations: 1,
        worker_budget: team,
        uniform_workers: Some(team),
        admitted: team,
        isa,
        skipped: false,
        reused: false,
        fenced: true,
        materialized: false,
        debug_build: false,
        failed: None,
    }
}

#[test]
fn dispatch_floor_is_serial_only_and_still_rejects_too_fast_serial_work() {
    let calibration = probe(0.0);
    let mut measurement = observed(1, 1);
    measurement.flops = 0;
    measurement.issued_bytes = 4;
    measurement.output_bytes = 4;

    let serial = shape_roofline(&calibration, &measurement, (40, true));
    assert_eq!(serial.level, "dispatch_floor");
    assert!(serial.calibration_failed);
    assert_eq!(serial.fraction, 1.25);

    measurement.worker_budget = 2;
    measurement.admitted = 2;
    measurement.uniform_workers = Some(2);
    let pooled = shape_roofline(&calibration, &measurement, (40, true));
    assert_eq!(pooled.attainable, 0.0);
    assert!(!pooled.calibration_failed);
}

#[test]
fn write_only_roofline_uses_output_bytes_and_write_band() {
    let mut measurement = observed(1, 1);
    measurement.flops = 0;
    measurement.output_bytes = 1_000_000;
    measurement.issued_bytes = measurement.output_bytes;
    measurement.logical_bytes = measurement.output_bytes;
    measurement.write_only = true;

    let mut calibration = probe(0.0);
    calibration.bandwidth.push(Band {
        level: "L3",
        op: "write",
        bytes_per_second: 2.0e10,
        working_set_bytes: 1_000_000,
        command: "probe_write".to_string(),
        samples: vec![2.0e10],
        per_cpu: Vec::new(),
    });

    let shaped = shape_roofline(&calibration, &measurement, (1_000_000, true));
    assert_eq!(shaped.band_op, "write");
    assert!(shaped.bandwidth_known);
    assert_eq!(shaped.fraction, 0.05);
}

#[test]
fn serial_l3_ceiling_uses_measured_nearest_footprint() {
    let mut calibration = probe(0.0);
    calibration.caches[0].bytes = 37_748_736;
    calibration.bandwidth.clear();

    for (working_set_bytes, bytes_per_second) in [
        (6_291_456, 55.0e9),
        (9_437_184, 52.0e9),
        (18_874_368, 44.0e9),
    ] {
        calibration.bandwidth.push(Band {
            level: "L3",
            op: "copy",
            bytes_per_second,
            working_set_bytes,
            command: format!("probe_copy working_set={working_set_bytes}"),
            samples: vec![bytes_per_second],
            per_cpu: Vec::new(),
        });
    }

    let mut measurement = observed(1, 1);
    measurement.output_bytes = 3_211_264;
    measurement.issued_bytes = 6_422_528;
    let not = shape_roofline(&calibration, &measurement, (1_000_000, true));
    assert_eq!(not.band_working_set_bytes, Some(6_291_456));

    measurement.issued_bytes = 9_633_792;
    let and = shape_roofline(&calibration, &measurement, (1_000_000, true));
    assert_eq!(and.band_working_set_bytes, Some(9_437_184));

    measurement.admitted = 2;
    measurement.uniform_workers = Some(2);
    assert!(!shape_roofline(&calibration, &measurement, (1_000_000, true)).bandwidth_known);
}

#[test]
fn boolean_rows_use_same_stream_count_and_still_reject_a_low_ceiling() {
    let mut calibration = probe(0.0);
    calibration.caches[0].bytes = 37_748_736;
    calibration.bandwidth.clear();

    for (op, working_set_bytes, bytes_per_second) in
        [("map", 6_291_456, 45.0e9), ("triad", 9_437_184, 45.0e9)]
    {
        calibration.bandwidth.push(Band {
            level: "L3",
            op,
            bytes_per_second,
            working_set_bytes,
            command: format!("probe_{op} working_set={working_set_bytes}"),
            samples: vec![bytes_per_second],
            per_cpu: Vec::new(),
        });
    }

    let mut measurement = observed(3, 1);
    measurement.boolean = true;
    measurement.flops = 0;
    measurement.output_bytes = 3_211_264;
    measurement.issued_bytes = measurement.output_bytes * 2;

    let unary = shape_roofline(&calibration, &measurement, (120_000, true));
    assert_eq!(unary.band_op, "map");
    assert_eq!(unary.band_working_set_bytes, Some(6_291_456));
    assert!(unary.calibration_failed);
    assert_eq!(unary.unit, "invocations_per_second");

    measurement.issued_bytes = measurement.output_bytes * 3;
    let binary = shape_roofline(&calibration, &measurement, (180_000, true));
    assert_eq!(binary.band_op, "triad");
    assert_eq!(binary.band_working_set_bytes, Some(9_437_184));
    assert!(binary.calibration_failed);
    assert_eq!(binary.unit, "invocations_per_second");
}

#[test]
fn near_cache_capacity_uses_measured_transition_band_and_keeps_failure_gate() {
    let mut measurement = observed(1, 1);
    measurement.issued_bytes = 38_010_884;
    measurement.logical_bytes = measurement.issued_bytes;
    measurement.output_bytes = 4;
    measurement.flops = 9_502_720;

    let mut calibration = probe(0.0);
    calibration.caches[0].bytes = 37_748_736;
    calibration.peaks[0].flops_per_second = 1.0e12;
    calibration.bandwidth.push(Band {
        level: "L3",
        op: "read",
        bytes_per_second: 40.0e9,
        working_set_bytes: 18_874_368,
        command: "probe_read".to_string(),
        samples: vec![40.0e9],
        per_cpu: Vec::new(),
    });
    calibration.bandwidth.push(Band {
        level: "DRAM",
        op: "read",
        bytes_per_second: 23.0e9,
        working_set_bytes: 75_497_472,
        command: "probe_read".to_string(),
        samples: vec![23.0e9],
        per_cpu: Vec::new(),
    });

    let transition = shape_roofline(&calibration, &measurement, (1_218_000, true));
    assert_eq!(transition.level, "L3/DRAM transition");
    assert!(transition.bandwidth_known);
    assert!(!transition.calibration_failed);
    assert_eq!(transition.dram_bytes, 0);

    measurement.issued_bytes = 75_497_472;
    let dram = shape_roofline(&calibration, &measurement, (1_218_000, true));
    assert_eq!(dram.level, "DRAM");
    assert!(dram.calibration_failed);
}

pub(super) fn probe(variability: f64) -> ProbeReport {
    ProbeReport {
        dispatch_floor_ns: 50.0,
        floor_path: "fill",
        floor_paths: Vec::new(),
        variability,
        bandwidth: vec![Band {
            level: "L3",
            op: "copy",
            bytes_per_second: 1.0e10,
            working_set_bytes: 1_000_000,
            command: "probe".to_string(),
            samples: vec![1.0e10],
            per_cpu: Vec::new(),
        }],
        peaks: vec![Peak {
            isa: "scalar",
            flops_per_second: 1.0e9,
        }],
        caches: vec![CacheSize {
            level: "L3",
            bytes: 8_000_000,
        }],
        repeats: 1,
        floor_samples: vec![50.0],
    }
}

#[test]
fn high_noise_rejects_efficiency_labels() {
    let shaped = shape_roofline(&probe(1.5), &observed(1, 1), (1_000, true));
    assert!(shaped.noise_hit);
    assert!(!shaped.efficient);
    assert!(!shaped.peak_known);
    assert!(!shaped.bandwidth_known);
    assert_eq!(shaped.attainable, 0.0);
}

#[test]
fn missing_isa_tier_keeps_peak_unknown() {
    let shaped = shape_roofline(&probe(0.1), &observed(3, 1), (1_000, true));
    assert!(!shaped.peak_known);
    assert!(!shaped.efficient);
    assert!(peak_of(&probe(0.1), &observed(3, 1)).is_none());
}

#[test]
fn team_mismatch_keeps_peak_unknown() {
    assert!(peak_of(&probe(0.1), &observed(1, 8)).is_none());
    let shaped = shape_roofline(&probe(0.1), &observed(1, 8), (1_000, true));
    assert!(!shaped.peak_known);
    assert!(!shaped.efficient);
}

#[test]
fn ceiling_overshoot_is_a_calibration_failure_and_band_follows_traffic() {
    // 1e4 FLOP over 1 MB issued at 1e10 B/s: attainable 1e8 FLOP/s.
    let fast = shape_roofline(&probe(0.1), &observed(1, 1), (1_000, true));
    assert_eq!(fast.band_op, "copy");
    assert!(fast.fraction > 1.0 + super::CALIBRATION_MARGIN);
    assert!(fast.calibration_failed);
    assert!(!fast.efficient);

    let slow = shape_roofline(&probe(0.1), &observed(1, 1), (200_000, true));
    assert!(!slow.calibration_failed);

    let mut reduction = observed(1, 1);
    reduction.output_bytes = 1_000;
    let shaped = shape_roofline(&probe(0.1), &reduction, (1_000, true));
    assert_eq!(shaped.band_op, "read");
    assert!(!shaped.bandwidth_known);
    assert!(!shaped.calibration_failed);
}

pub(super) fn traffic_case(
    geometry: (u32, u32),
    path: (&str, &str),
) -> (
    crate::benchmark::scopes::WorkItem,
    crate::worker::WorkerOutcome,
    Observed,
) {
    use crate::worker::{PathId, TimedFacts, TimingPattern, TimingScope, WorkerOutcome};

    let (numel, workers) = geometry;
    let (configuration, version) = path;

    let item = crate::benchmark::scopes::WorkItem {
        scope: TimingScope::ForwardWarm,
        workers,
        rank_a: 1,
        dims_a: [numel, 1, 1],
        rank_b: 1,
        dims_b: [numel, 1, 1],
        pattern: TimingPattern::Repeated,
        ..crate::benchmark::scopes::WorkItem::base("traffic-proof".into(), "pow", "proof")
    };

    let bytes = u64::from(numel) * 12;
    let outcome = WorkerOutcome::Timed {
        facts: TimedFacts::new(1_000, (u64::from(numel), bytes, bytes, bytes))
            .with_output(u64::from(numel) * 4, 1)
            .with_grant(workers, workers)
            .with_isa(3)
            .with_flags(4),
        owner_walls: Vec::new(),
        paths: vec![PathId::with_schedule(
            ("pow_cpu_avx2", version),
            (configuration, workers),
        )],
    };

    let measurement = super::observe(&outcome);
    (item, outcome, measurement)
}

#[test]
fn guarded_pow_traffic_counts_full_groups_and_retains_tail_cache_estimates() {
    use crate::benchmark::timing_traffic::adjust;

    let version = "1.0.0";
    for (numel, workers, configuration, skipped) in [
        (0, 1, "serial-masked-edge", 0),
        (1, 1, "serial-masked-edge", 0),
        (7, 1, "serial-masked-edge", 0),
        (8, 1, "serial-masked-edge", 8),
        (9, 1, "serial-masked-edge", 8),
        (9, 1, "serial-scalar-cleanup", 8),
        (1025, 1, "serial-masked-edge", 1024),
        (9, 2, "team2-scalar-cleanup", 0),
        (1025, 2, "team2-scalar-cleanup", 0),
        (35, 4, "team4-scalar-cleanup", 0),
        (8193, 4, "team4-scalar-cleanup", 0),
    ] {
        let (item, outcome, mut measurement) =
            traffic_case((numel, workers), (configuration, version));

        let original = u64::from(numel) * 12;
        let note = adjust(&item, &outcome, &mut measurement);

        assert_eq!(measurement.issued_bytes, original - skipped * 4);
        assert_eq!(measurement.logical_bytes, original);
        assert_eq!(measurement.cache_bytes, original);
        assert_eq!(
            measurement.flops,
            if skipped != 0 && skipped == u64::from(numel) {
                0
            } else {
                u64::from(numel)
            }
        );
        assert_eq!(note.is_some(), skipped != 0 || workers > 1);

        if let Some(note) = note {
            if workers > 1 {
                assert!(
                    note.contains("active issued traffic and matched pooled ceiling are unknown")
                );
            } else {
                assert!(note.contains(&format!("pow_cpu_avx2@{version},")));
                assert!(note.contains("active cache footprint unknown"));
                assert!(note.contains(&format!("{skipped} lanes")));
            }
        }
    }
}

#[test]
fn conditional_traffic_rejects_unproven_paths_domains_and_scopes() {
    use crate::benchmark::timing_traffic::adjust;
    use crate::worker::{PathId, TimingPattern, TimingScope, WorkerOutcome};

    let version = "1.0.0";
    for mutation in 1..19 {
        let (mut item, mut outcome, mut measurement) =
            traffic_case((1025, 1), ("serial-masked-edge", version));

        let WorkerOutcome::Timed { paths, .. } = &mut outcome else {
            unreachable!()
        };

        match mutation {
            1 => paths.clear(), // Native reference carries no candidate paths.
            2 => item.pattern = TimingPattern::PowVaried,
            3 => item.pattern = TimingPattern::Transposed,
            4 => item.dims_b[0] = 1,
            5 => item.operation = "pow_scalar",
            6 => item.scope = TimingScope::ForwardBackward,
            7 => item.scope = TimingScope::ForwardCold,
            8 => paths[0] = PathId::with_schedule(("pow_cpu_avx2", version), ("unknown", 1)),
            9 => {
                paths[0] =
                    PathId::with_schedule(("pow_cpu_avx2", version), ("team2-scalar-cleanup", 1))
            }
            10 => paths.push(paths[0].clone()),
            11 => measurement.isa = 2,
            12 => measurement.admitted = 2,
            13 => measurement.issued_bytes -= 4,
            14 => measurement.output_bytes -= 4,
            15 => item.boolean = true,
            16 => item.fanout = 2,
            17 => {
                paths[0] =
                    PathId::with_schedule(("pow_cpu_sse", version), ("serial-scalar-cleanup", 1))
            }
            18 => measurement.flops += 1,
            _ => unreachable!(),
        }

        let original = measurement.issued_bytes;
        assert!(
            adjust(&item, &outcome, &mut measurement).is_none(),
            "version {version}, mutation {mutation}"
        );
        assert_eq!(measurement.issued_bytes, original);
    }
}

#[test]
fn corrected_pow_traffic_still_rejects_a_ceiling_overshoot() {
    let version = "1.0.0";
    let (item, outcome, mut measurement) =
        traffic_case((100_000, 1), ("serial-masked-edge", version));
    assert!(crate::benchmark::timing_traffic::adjust(&item, &outcome, &mut measurement).is_some());
    assert_eq!(measurement.issued_bytes, 800_000);
    assert_eq!(measurement.flops, 0);

    let shaped = shape_roofline(&probe(0.0), &measurement, (1_000, true));
    assert!(shaped.fraction > 1.0 + super::CALIBRATION_MARGIN);
    assert!(shaped.calibration_failed);
    assert!(!shaped.efficient);

    let (status, _) = crate::benchmark::timing_status::status_of(&measurement, (&shaped, 1_000), 0);
    assert_eq!(status, "fail");
}

#[test]
fn planned_layout_patterns_preserve_shape_class() {
    use crate::worker::TimingPattern;

    let (mut item, _, _) = traffic_case((49, 1), ("serial-masked-edge", "1.0.0"));
    item.operation = "square";
    item.rank_a = 2;
    item.dims_a = [7, 7, 1];
    item.rank_b = 0;

    for (pattern, expected) in [
        (TimingPattern::Repeated, "contiguous-same"),
        (TimingPattern::Planned, "contiguous-same"),
        (TimingPattern::Transposed, "strided"),
        (TimingPattern::PlannedTransposed, "strided"),
    ] {
        item.pattern = pattern;
        assert_eq!(item.shape_class(), expected);
    }
}
