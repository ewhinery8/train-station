//! The record store, its bounds and the payback arithmetic, without a runtime.

use super::super::TuningPolicy;
use super::super::digest::HardwareFingerprint;
use super::super::record::{Candidate, Evidence, LadderEntry, Record, RecordState};
use super::super::stats::Payback;
use super::super::table::{SKETCH_BYTES, Timetable};
use crate::kernel::KernelConfiguration;

fn candidate(workers: u32) -> Candidate {
    let configuration = KernelConfiguration::OPAQUE;
    Candidate {
        kernel_index: workers,
        ordinal: 0,
        configuration,
    }
}

fn record(fingerprint: u64, key: &[u8]) -> Record {
    Record::new(fingerprint, key.into(), candidate(1))
}

fn table(entries: u32, bytes: u64) -> Timetable {
    Timetable::new(
        &TuningPolicy::new()
            .with_record_entries(entries)
            .with_record_bytes(bytes),
    )
}

#[test]
fn exact_key_bytes_decide_a_hit_and_a_replaced_record_keeps_one_slot() {
    let mut table = table(16, 1 << 20);
    assert_eq!(table.capacity(), 16);
    table.insert(record(0, b"alpha"));
    table.insert(record(0, b"beta"));
    let alpha = table.probe(0, |bytes| bytes == b"alpha").expect("alpha");
    assert_eq!(&*alpha.record.key, b"alpha");
    assert!(table.probe(0, |bytes| bytes == b"gamma").is_none());
    assert!(
        table.probe(1, |_| true).is_none(),
        "a fingerprint alone is not a hit"
    );
    table.insert(record(0, b"alpha"));
    assert_eq!(table.entries(), 2, "the same key replaces its record");
}

#[test]
fn a_full_set_evicts_its_oldest_and_the_byte_cap_evicts_the_oldest_overall() {
    let mut table = table(4, 1 << 20);
    for index in 0..4u8 {
        table.insert(record(0, &[index]));
    }
    assert_eq!(table.entries(), 4);
    let evicted = table.insert(record(0, &[9])).evicted;
    assert_eq!(evicted, 1);
    assert!(
        table.probe(0, |bytes| bytes == [0]).is_none(),
        "first in, first out"
    );
    assert!(table.probe(0, |bytes| bytes == [9]).is_some());

    let one = record(0, &[0]).bytes();
    let mut small = Timetable::new(
        &TuningPolicy::new()
            .with_record_entries(512)
            .with_record_bytes(3 * one as u64),
    );
    for index in 0..6u64 {
        small.insert(record(index, &[index as u8]));
    }
    assert_eq!(small.entries(), 3);
    assert!(small.bytes() <= 3 * one);
    assert!(small.probe(5, |_| true).is_some(), "the newest survives");
    assert!(small.probe(0, |_| true).is_none(), "the oldest went first");
    let giant = Record::new(7, vec![0u8; 4 * one].into(), candidate(1));
    assert!(
        !small.insert(giant).stored,
        "a record over the cap is refused"
    );
}

#[test]
fn the_sketch_saturates_ages_and_clears_and_a_new_machine_flushes_the_table() {
    let mut table = table(16, 1 << 20);
    let mut seen = 0;
    for _ in 0..300 {
        seen = table.sight(3 << 32);
    }
    assert_eq!(seen, u8::MAX, "saturating byte counters");
    table.forget(3 << 32);
    assert_eq!(table.sight(3 << 32), 1);
    assert_eq!(SKETCH_BYTES, 4096);
    for _ in 0..10_000 {
        table.sight(1 << 32);
    }
    assert!(
        table.sight(3 << 32) <= 2,
        "aging halves counters of idle keys"
    );

    let (first, second) = (
        HardwareFingerprint::from_digest(1),
        HardwareFingerprint::from_digest(2),
    );
    assert!(!table.bind(first), "the first bind has nothing to flush");
    table.insert(record(0, b"kept"));
    assert!(!table.bind(first), "the same machine keeps its records");
    assert_eq!(table.entries(), 1);
    assert!(table.bind(second), "a different machine drops them");
    assert_eq!((table.entries(), table.bytes()), (0, 0));
}

#[test]
fn confidence_expires_after_a_window_of_slow_samples_and_the_cooldown_doubles() {
    let policy = TuningPolicy::new()
        .with_stale_window(2)
        .with_cooldown_calls(10);
    let measured = record(0, b"k");
    measured.state.set(RecordState::Measured);
    let evidence = Evidence {
        winner_nanos: 100,
        ..Evidence::default()
    };
    let measured = Record {
        evidence,
        ..measured
    };
    assert!(
        !measured.observe(140, &policy),
        "inside the 50 percent band"
    );
    assert!(
        !measured.observe(400, &policy),
        "one slow sample is not a window"
    );
    assert!(
        !measured.observe(120, &policy),
        "a fast sample resets the streak"
    );
    assert!(!measured.observe(400, &policy));
    assert!(measured.observe(400, &policy));
    assert_eq!(measured.state.get(), RecordState::Stale);
    assert_eq!(measured.cooldown.get(), 10);
    measured.state.set(RecordState::Measured);
    for _ in 0..2 {
        measured.observe(900, &policy);
    }
    assert_eq!(
        measured.cooldown.get(),
        20,
        "each stale mark doubles the cooldown"
    );
    for _ in 0..12 {
        measured
            .staleness
            .set(measured.staleness.get().saturating_add(1));
    }
    assert_eq!(measured.cooldown_for(&policy), 10 << 8, "capped at 2^8");
    let calls = measured.cooldown.get();
    for _ in 1..calls {
        assert!(!measured.cool());
    }
    assert!(measured.cool(), "due exactly when the cooldown is spent");
}

#[test]
fn the_ladder_picks_the_largest_measured_team_that_fits() {
    let mut full = record(0, b"k");
    full.ladder = vec![
        LadderEntry {
            workers: 4,
            candidate: candidate(4),
        },
        LadderEntry {
            workers: 2,
            candidate: candidate(2),
        },
    ]
    .into_boxed_slice();
    assert_eq!(full.ladder_pick(3).map(|pick| pick.kernel_index), Some(2));
    assert_eq!(full.ladder_pick(4).map(|pick| pick.kernel_index), Some(4));
    assert!(full.ladder_pick(1).is_none());
}

#[test]
fn payback_reports_a_break_even_only_beyond_the_uncertainty() {
    let clear = Payback::new(10_000, 600, 50);
    assert_eq!(clear.break_even(), Some(17), "ceil(10000 / 600)");
    for (calls, net) in [(1u64, -9_400), (10, -4_000), (100, 50_000), (1000, 590_000)] {
        assert_eq!(clear.net_nanos(calls), net);
    }
    assert_eq!(
        Payback::new(10_000, 50, 50).break_even(),
        None,
        "saving inside the noise"
    );
    assert_eq!(Payback::new(10_000, 0, 0).break_even(), None);
    assert_eq!(Payback::new(0, 10, 1).break_even(), Some(0));
}
