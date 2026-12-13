//! Export and import: round trips, rejected blobs and an exhaustive malformed-input sweep.

use super::super::wire::checksum;
use super::super::{ImportOutcome, TuningMode, TuningPolicy};
use crate::Runtime;
use crate::kernel::SelectionKind;
use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, eager, last, probe, runtime_with, tune,
};

const NUMEL: usize = 64;

/// Recomputes the trailing checksum after a test edited the body.
pub(in super::super) fn reseal(mut blob: Vec<u8>) -> Vec<u8> {
    let body = blob.len() - 8;
    let sum = checksum(&blob[..body]);
    blob[body..].copy_from_slice(&sum.to_le_bytes());
    blob
}

fn measured_probe() -> Runtime {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    tune(&runtime, NUMEL, 300);
    assert_eq!(runtime.tuning_stats().measured(), 1);
    runtime
}

fn fresh_probe() -> Runtime {
    runtime_with(vec![BASE, FAST], eager())
}

#[test]
fn an_empty_table_exports_a_valid_empty_blob_and_the_export_is_deterministic() {
    let runtime = fresh_probe();
    let empty = runtime.export_tuning();
    assert_eq!(&empty[..8], b"TSTUNE\0\x01");
    let report = fresh_probe().import_tuning(&empty);
    assert_eq!(report.outcome(), ImportOutcome::Accepted);
    assert_eq!((report.records(), report.accepted()), (0, 0));
    let measured = measured_probe();
    assert_eq!(measured.export_tuning(), measured.export_tuning());
    assert_ne!(measured.export_tuning(), empty);
}

#[test]
fn a_single_operation_record_selects_the_same_schedule_in_a_fresh_runtime_with_no_trials() {
    let source = measured_probe();
    let blob = source.export_tuning();
    let fresh = fresh_probe();
    let report = fresh.import_tuning(&blob);
    assert_eq!(report.outcome(), ImportOutcome::Accepted);
    assert_eq!(
        (report.records(), report.accepted(), report.kept()),
        (1, 1, 0)
    );
    assert_eq!(fresh.tuning_stats().imported(), 1);

    let path = last(&probe::<0>(&fresh, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Measured);
    assert_eq!(path.configuration().name(), "probe-fast");
    let stats = fresh.tuning_stats();
    assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0), "{stats:?}");
    assert_eq!(stats.import_ineligible(), 0);
    // Exporting the revalidated record round-trips the same bytes.
    assert_eq!(fresh.export_tuning(), blob);
}

#[test]
fn foreign_stale_and_unknown_format_blobs_are_ignored_and_counted() {
    let blob = measured_probe().export_tuning();
    let fresh = fresh_probe();
    // header: magic 8, format 2, count 4, hardware 8, revision 8, length 4
    let mut foreign = blob.clone();
    foreign[14] ^= 0x5a;
    let mut stale = blob.clone();
    stale[22] ^= 0x5a;
    let mut format = blob.clone();
    format[8] = 99;

    for (forged, expected) in [
        (foreign, ImportOutcome::Foreign),
        (stale, ImportOutcome::Stale),
        (format, ImportOutcome::Stale),
    ] {
        let report = fresh.import_tuning(&reseal(forged));
        assert_eq!(report.outcome(), expected);
        assert_eq!((report.records(), report.accepted()), (0, 0));
    }

    let stats = fresh.tuning_stats();
    assert_eq!(
        (
            stats.import_foreign(),
            stats.import_stale(),
            stats.imported()
        ),
        (1, 2, 0)
    );
    assert_eq!(stats.records(), 0);
    let path = last(&probe::<0>(&fresh, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Analytical);
}

#[test]
fn an_imported_record_that_is_no_longer_legal_is_dropped_and_counted() {
    let blob = measured_probe().export_tuning();
    // The record stores the winner's identity text: rename it to a schedule that no
    // kernel offers. Same length keeps the structure; the checksum is recomputed.
    let needle = b"probe-fast";
    let at = blob
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("the winner's name is stored");

    let mut edited = blob.clone();
    edited[at..at + needle.len()].copy_from_slice(b"probe-ghos");
    let fresh = fresh_probe();
    let report = fresh.import_tuning(&reseal(edited));
    assert_eq!(report.outcome(), ImportOutcome::Accepted);
    assert_eq!(report.accepted(), 1);

    let path = last(&probe::<0>(&fresh, NUMEL));
    assert_eq!(path.selection(), SelectionKind::Analytical);
    let stats = fresh.tuning_stats();
    assert_eq!(stats.import_ineligible(), 1, "{stats:?}");
    assert_eq!(stats.records(), 0, "the record was dropped");
    assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0));
}

#[test]
fn every_truncation_and_bit_flip_is_rejected_without_a_panic() {
    let blob = measured_probe().export_tuning();
    let fresh = fresh_probe();
    for length in 0..blob.len() {
        let report = fresh.import_tuning(&blob[..length]);
        assert_eq!(report.outcome(), ImportOutcome::Corrupt, "length {length}");
    }
    for index in 0..blob.len() {
        for bit in [0u8, 3, 7] {
            let mut flipped = blob.clone();
            flipped[index] ^= 1 << bit;
            let report = fresh.import_tuning(&flipped);
            assert_eq!(
                report.outcome(),
                ImportOutcome::Corrupt,
                "byte {index} bit {bit}"
            );
        }
    }

    let mut longer = blob.clone();
    longer.extend_from_slice(&[0; 9]);
    assert_eq!(
        fresh.import_tuning(&longer).outcome(),
        ImportOutcome::Corrupt
    );
    assert_eq!(fresh.tuning_stats().records(), 0, "nothing was read in");
    assert_eq!(fresh.tuning_stats().imported(), 0);
    assert!(fresh.tuning_stats().import_corrupt() >= blob.len() as u64);
}

#[test]
fn malformed_content_with_a_valid_checksum_never_panics_and_never_retains_a_bad_record() {
    let blob = measured_probe().export_tuning();
    for index in 34..blob.len() - 8 {
        for pattern in [0x00u8, 0xff, 0x80, 0x01] {
            let fresh = fresh_probe();
            let mut edited = blob.clone();
            edited[index] = pattern;
            let report = fresh.import_tuning(&reseal(edited));
            assert!(matches!(
                report.outcome(),
                ImportOutcome::Accepted | ImportOutcome::Corrupt | ImportOutcome::Stale
            ));

            // Whatever was accepted must also be survivable when a call finds it.
            probe::<0>(&fresh, NUMEL);
        }
    }

    let fresh = fresh_probe();
    for length in 34..blob.len() - 8 {
        let mut edited = blob[..length].to_vec();
        let body = length;
        edited.extend_from_slice(&checksum(&edited[..body]).to_le_bytes());
        let report = fresh.import_tuning(&edited);
        assert_ne!(report.outcome(), ImportOutcome::Foreign);
    }
    assert!(fresh.tuning_stats().records() <= 1);
}

#[test]
fn a_disabled_runtime_exports_empty_and_ignores_imports() {
    let disabled = runtime_with(
        vec![BASE, FAST],
        TuningPolicy::new().with_mode(TuningMode::Disabled),
    );
    let blob = disabled.export_tuning();
    assert_eq!(
        disabled
            .import_tuning(&measured_probe().export_tuning())
            .outcome(),
        ImportOutcome::Disabled
    );
    assert_eq!(fresh_probe().import_tuning(&blob).records(), 0);
}

#[test]
fn an_import_never_replaces_a_record_the_runtime_already_measured() {
    let source = measured_probe();
    let blob = source.export_tuning();
    let report = source.import_tuning(&blob);
    assert_eq!((report.accepted(), report.kept()), (0, 1));
    assert_eq!(source.tuning_stats().records(), 1);
}
