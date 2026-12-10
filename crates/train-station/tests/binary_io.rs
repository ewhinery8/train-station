#![cfg(feature = "io")]

//! Selection, instrumented reads and integrity scope of binary archives: header-only
//! inspection, ranged selected loads and digest verification.
mod binary_support;
use std::io::Cursor;

use train_station::default_runtime;
use train_station::io::{Archive, ArchiveReadOptions, IoErrorKind, Limits, LoadContext};

use binary_support::recording::{Recording, bytes_read};
use binary_support::sample::sample;
use binary_support::{archive as assemble, hex};

#[test]
fn inspection_reads_only_the_header_and_selected_loads_read_only_selected_ranges() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    for digests in [false, true] {
        let bytes = sample(digests);
        let total = bytes.len();
        let (reader, log) = Recording::new(bytes);

        let mut archive = Archive::open(reader, Limits::default()).unwrap();
        let opened = bytes_read(&log);
        let payload_total: usize = archive
            .entries()
            .iter()
            .map(|entry| entry.wire_bytes())
            .sum();

        assert_eq!(
            opened + payload_total,
            total,
            "open read exactly the prefix and header"
        );
        let payload_start = opened as u64;
        assert!(
            log.borrow()
                .iter()
                .all(|read| read.0 + read.1 as u64 <= payload_start)
        );
        assert_eq!(
            archive.metadata().digests().len(),
            if digests { 5 } else { 0 }
        );

        log.borrow_mut().clear();
        // One entry, integrity enabled: exactly its range, each byte once.
        let selected = archive.entry("w2").unwrap().wire_range();
        let loaded = archive.load(&["w2"], &context).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(bytes_read(&log), selected.len());

        let (low, high) = (
            payload_start + selected.start as u64,
            payload_start + selected.end as u64,
        );
        assert!(
            log.borrow()
                .iter()
                .all(|read| read.0 >= low && read.0 + read.1 as u64 <= high)
        );

        // Two entries in requested (not file) order read exactly their two ranges.
        log.borrow_mut().clear();
        let pair = archive.load(&["w4", "w1"], &context).unwrap();
        assert_eq!(
            pair.iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["w4", "w1"]
        );

        let want =
            archive.entry("w4").unwrap().wire_bytes() + archive.entry("w1").unwrap().wire_bytes();
        assert_eq!(bytes_read(&log), want);

        log.borrow_mut().clear();
        assert!(archive.load(&[], &context).unwrap().is_empty());
        assert!(log.borrow().is_empty(), "empty selection reads nothing");
        let all = archive.load_all(&context).unwrap();
        assert_eq!(all.len(), 5);
        assert_eq!(bytes_read(&log), payload_total);
    }
}

#[test]
fn selection_rejects_repeated_and_missing_names_before_any_read() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let (reader, log) = Recording::new(sample(true));
    let mut archive = Archive::open(reader, Limits::default()).unwrap();
    log.borrow_mut().clear();
    let live = runtime.memory_stats().requested_live_bytes();

    for names in [
        &["w1", "w1"][..],
        &["w1", "nope"],
        &["nope"],
        &["w1", "w2", "w1"],
    ] {
        let error = archive.load(names, &context).err().unwrap();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{names:?}");
    }

    assert!(log.borrow().is_empty());
    assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
}

#[test]
fn load_all_and_selected_digests_detect_corruption_exactly_where_selected() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let good = sample(true);
    let archive = Archive::open(Cursor::new(good.clone()), Limits::default()).unwrap();
    let payload_start = good.len()
        - archive
            .entries()
            .iter()
            .map(|entry| entry.wire_bytes())
            .sum::<usize>();

    for entry in archive.entries() {
        let mut bad = good.clone();
        // First, middle and last byte of the canonical range.
        for offset in [0, entry.wire_bytes() / 2, entry.wire_bytes() - 1] {
            bad[payload_start + entry.wire_range().start + offset] ^= 0x01;
            let mut archive = Archive::open(Cursor::new(bad.clone()), Limits::default()).unwrap();
            let error = archive.load_all(&context).err().unwrap();
            assert_eq!(
                error.kind(),
                IoErrorKind::Integrity,
                "{} byte {offset}",
                entry.name()
            );
            assert_eq!(
                archive
                    .load(&[entry.name()], &context)
                    .err()
                    .unwrap()
                    .kind(),
                IoErrorKind::Integrity
            );

            // An unselected corrupt payload is neither read nor claimed verified.
            let other = archive
                .entries()
                .iter()
                .find(|other| other.name() != entry.name())
                .unwrap()
                .name()
                .to_owned();
            assert_eq!(archive.load(&[other.as_str()], &context).unwrap().len(), 1);
            bad[payload_start + entry.wire_range().start + offset] ^= 0x01;
        }
    }

    // Without declared digests a same-length corruption is not detectable (documented).
    let plain = sample(false);
    let mut bad = plain.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;
    let mut archive = Archive::open(Cursor::new(bad), Limits::default()).unwrap();
    assert!(archive.load_all(&context).is_ok());

    // A required digest rejects the undeclaring archive but only for selected entries.
    let strict = ArchiveReadOptions::new(Limits::default()).require_digests(true);
    let mut archive = Archive::open_with(Cursor::new(plain), &strict).unwrap();
    assert_eq!(
        archive.load(&["w1"], &context).err().unwrap().kind(),
        IoErrorKind::Integrity
    );
    assert!(archive.load(&[], &context).unwrap().is_empty());

    let mut archive = Archive::open_with(Cursor::new(good), &strict).unwrap();
    assert_eq!(archive.load_all(&context).unwrap().len(), 5);
}

#[test]
fn partial_digest_declarations_verify_only_declared_selected_entries() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let payload = hex("0000803f 00000040");

    let header = concat!(
        r#"{"__metadata__":{"train_station.sha256":"{\"a\":\"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37\"}"},"#,
        r#""a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#
    );

    let mut archive =
        Archive::open(Cursor::new(assemble(header, &payload)), Limits::default()).unwrap();

    // `a` declares the digest of a different payload (the two-element one); `b` declares none.
    assert_eq!(
        archive.load(&["a"], &context).err().unwrap().kind(),
        IoErrorKind::Integrity
    );
    assert_eq!(archive.load(&["b"], &context).unwrap().len(), 1);

    let strict = ArchiveReadOptions::new(Limits::default()).require_digests(true);
    let mut archive = Archive::open_with(Cursor::new(assemble(header, &payload)), &strict).unwrap();
    assert_eq!(
        archive.load(&["b"], &context).err().unwrap().kind(),
        IoErrorKind::Integrity
    );
}
