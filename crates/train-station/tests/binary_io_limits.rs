#![cfg(feature = "io")]

//! Limits and codecs of binary archives: borrowed snapshots, context limits, codec resolution
//! and custom codecs.
mod binary_support;
use std::io::{self, Cursor, Write};

use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, CodecRegistry, Encoding, IoErrorKind, Limits,
    LimitsSpec, LoadContext, write_archive,
};
use train_station::{BuiltinCpuProvider, Runtime, Tensor, default_runtime};

use binary_support::recording::{Recording, bytes_read};
use binary_support::sample::sample;
use binary_support::{
    Padded, PaddedCodec, borrowed, hex, padded_registry, padded_runtime, padded_tensor,
    table_tensors,
};

#[test]
fn header_limits_reject_one_excess_unit_without_payload_reads_or_tensor_checkouts() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let limits = Limits::try_new(LimitsSpec {
        entries: 1,
        rank: 1,
        name_bytes: 1,
        ..LimitsSpec::default()
    })
    .unwrap();
    let context = LoadContext::new(&runtime).with_limits(limits);

    for header in [
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1,1],"data_offsets":[0,1]}}"#,
        r#"{"ab":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        r#"{"\u0061b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        r#"{"__metadata__":{"ab":"v"},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
    ] {
        let bytes = binary_support::archive(header, &[7]);
        let payload_start = bytes.len() - 1;
        let (reader, log) = Recording::new(bytes);
        let takes = runtime.memory_diagnostics().takes;
        let outcome =
            Archive::open_with(reader, &context).and_then(|mut archive| archive.load_all(&context));
        assert_eq!(
            outcome.err().unwrap().kind(),
            IoErrorKind::Limit,
            "{header}"
        );
        assert_eq!(bytes_read(&log), payload_start);
        assert!(
            log.borrow()
                .iter()
                .all(|&(start, count)| start as usize + count <= payload_start)
        );
        assert_eq!(runtime.memory_diagnostics().takes, takes);
    }

    // Metadata is not a tensor entry, and all three tensor bounds are inclusive.
    let bytes = binary_support::archive(
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"__metadata__":{"k":"v"}}"#,
        &[7],
    );

    let (reader, log) = Recording::new(bytes);
    let mut archive = Archive::open_with(reader, &context).unwrap();
    log.borrow_mut().clear();

    let loaded = archive.load(&["a"], &context).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0, "a");
    assert_eq!(loaded[0].1.to_vec::<u8>().unwrap(), [7]);
    assert_eq!(bytes_read(&log), 1);
}

#[test]
fn selection_count_is_checked_before_resolving_or_copying_selected_names() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let limits = Limits::try_new(LimitsSpec {
        entries: 1,
        ..LimitsSpec::default()
    })
    .unwrap();
    let context = LoadContext::new(&runtime).with_limits(limits);

    let bytes = binary_support::archive(
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[7],
    );

    // The load context alone bounds the selection. Unknown and duplicate names must not mask
    // an excessive cardinality, and a failed selection leaves the archive usable.
    let (reader, log) = Recording::new(bytes.clone());
    let mut archive = Archive::open_with(reader, &context).unwrap();

    log.borrow_mut().clear();
    let takes = runtime.memory_diagnostics().takes;

    for names in [["a", "a"], ["a", "missing"]] {
        let error = archive.load(&names, &context).err().unwrap();
        assert_eq!(error.kind(), IoErrorKind::Limit);
        assert_eq!(error.to_string(), "entries limit 1 exceeded: 2");
        assert_eq!(bytes_read(&log), 0);
        assert_eq!(runtime.memory_diagnostics().takes, takes);
    }

    let loaded = archive.load(&["a"], &context).unwrap();
    assert_eq!(loaded[0].1.to_vec::<u8>().unwrap(), [7]);
    assert_eq!(bytes_read(&log), 1);

    // load_all also checks before collecting its selection under a tighter load policy.
    let zero = Limits::try_new(LimitsSpec {
        entries: 0,
        ..limits.spec()
    })
    .unwrap();

    let (reader, log) = Recording::new(bytes);
    let mut archive = Archive::open(reader).unwrap();

    log.borrow_mut().clear();
    let takes = runtime.memory_diagnostics().takes;

    assert_eq!(
        archive
            .load_all(&context.with_limits(zero))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );
    assert_eq!(bytes_read(&log), 0);
    assert_eq!(runtime.memory_diagnostics().takes, takes);
}

#[test]
fn borrowed_batch_is_an_immutable_snapshot_during_a_write() {
    // `host_write` copies shared storage, so a mutation of an alias made while the writer is
    // being driven cannot change the bytes being saved or their digest.
    let original = Tensor::from_iter((0..100_000).map(|index| index as f32), &[100_000]).unwrap();
    let mut alias = original.clone();

    struct Mutating<'a> {
        sink: Vec<u8>,
        alias: &'a mut Tensor,
        done: bool,
    }

    impl Write for Mutating<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if !self.done && self.sink.len() > 1000 {
                self.done = true;
                let _guard = train_station::no_grad();
                self.alias
                    .host_write::<f32, _>(|values| values.fill(-1.0))
                    .unwrap();
            }
            self.sink.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let expected = original
        .to_binary(&ArchiveOptions::default().with_digests(true))
        .unwrap();

    let mut writer = Mutating {
        sink: Vec::new(),
        alias: &mut alias,
        done: false,
    };

    // Chunks of 64 KiB bypass the 64 KiB buffer, so the writer sees them directly.
    write_archive(
        &mut writer,
        &[("tensor", &original)],
        &ArchiveOptions::default().with_digests(true),
    )
    .unwrap();

    assert!(writer.done, "the alias was mutated mid-write");
    assert_eq!(writer.sink, expected);
    assert_eq!(
        alias.to_vec::<f32>().unwrap()[7],
        -1.0,
        "the alias itself did change"
    );
    assert_eq!(
        original.to_vec::<f32>().unwrap()[7],
        7.0,
        "the saved source did not"
    );
}

#[test]
fn each_call_checks_its_context_limits_before_any_payload_read() {
    let runtime = default_runtime().unwrap();
    let bytes = sample(false);
    let spec = LimitsSpec::default();
    let reads = |spec: LimitsSpec, names: &[&str]| {
        let (reader, log) = Recording::new(bytes.clone());
        let mut archive = Archive::open(reader).unwrap();
        log.borrow_mut().clear();
        let context = LoadContext::new(&runtime).with_limits(Limits::try_new(spec).unwrap());
        let outcome = archive.load(names, &context);
        (outcome.err().map(|error| error.kind()), bytes_read(&log))
    };
    // 70,000 f32 = 280,000 bytes: one entry fits exactly, the aggregate does not.
    for (tensor_bytes, expected) in [
        (280_000, (None, 280_000)),
        (279_999, (Some(IoErrorKind::Limit), 0)),
    ] {
        assert_eq!(
            reads(
                LimitsSpec {
                    tensor_bytes,
                    ..spec
                },
                &["w3"]
            ),
            expected
        );
    }

    for (selected_bytes, expected) in [
        (281_200, (None, 281_200)),
        (281_199, (Some(IoErrorKind::Limit), 0)),
    ] {
        assert_eq!(
            reads(
                LimitsSpec {
                    selected_bytes,
                    ..spec
                },
                &["w3", "w2"]
            ),
            expected
        );
    }

    // Opening and loading with one context; a later load with another context is bounded by
    // that context alone, never by a combination of the two.
    let tight = LoadContext::new(&runtime).with_limits(
        Limits::try_new(LimitsSpec {
            tensor_bytes: 1000,
            ..spec
        })
        .unwrap(),
    );
    let mut archive = Archive::open_with(Cursor::new(bytes.clone()), &tight).unwrap();

    let error = archive.load(&["w1"], &tight).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::Limit);
    assert!(
        error
            .to_string()
            .starts_with("tensor_bytes limit 1000 exceeded: "),
        "{error}"
    );
    assert_eq!(archive.load(&["w4"], &tight).unwrap().len(), 1);
    assert_eq!(
        archive
            .load(&["w1"], &LoadContext::new(&runtime))
            .unwrap()
            .len(),
        1
    );

    for (label, narrow) in [
        ("entries", LimitsSpec { entries: 2, ..spec }),
        (
            "metadata_bytes",
            LimitsSpec {
                metadata_bytes: 32,
                ..spec
            },
        ),
        (
            "encoded_bytes",
            LimitsSpec {
                encoded_bytes: 1000,
                ..spec
            },
        ),
        ("rank", LimitsSpec { rank: 0, ..spec }),
    ] {
        assert_eq!(
            reads(narrow, &["w1"]),
            (Some(IoErrorKind::Limit), 0),
            "{label}"
        );

        let context = LoadContext::new(&runtime).with_limits(Limits::try_new(narrow).unwrap());
        let error = Archive::open_with(Cursor::new(bytes.clone()), &context)
            .err()
            .unwrap();
        assert_eq!(error.kind(), IoErrorKind::Limit, "{label}");
        assert!(
            error.to_string().starts_with(&format!("{label} limit ")),
            "{label}: {error}"
        );
    }
}

#[test]
fn load_context_bounds_names_and_depth_before_any_payload_read() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let policy = |name_bytes, depth| {
        Limits::try_new(LimitsSpec {
            name_bytes,
            depth,
            ..LimitsSpec::default()
        })
        .unwrap()
    };

    let name = "abcdefghijklmnopqrst";
    let bytes = binary_support::archive(
        r#"{"abcdefghijklmnopqrst":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
        &[7, 9],
    );

    // Names and container depth cover the whole header, including unselected entries.
    // The root object, tensor object and shape/offset arrays require depth three.
    for names in [&[name][..], &["x"][..], &[][..]] {
        let (reader, log) = Recording::new(bytes.clone());
        let mut archive = Archive::open_with(
            reader,
            &LoadContext::new(&runtime).with_limits(policy(128, 64)),
        )
        .unwrap();
        log.borrow_mut().clear();
        let takes = runtime.memory_diagnostics().takes;

        for (limits, message) in [
            (policy(8, 3), "name_bytes limit 8 exceeded: 20"),
            (policy(19, 3), "name_bytes limit 19 exceeded: 20"),
            (policy(20, 2), "depth limit 2 exceeded: 3"),
        ] {
            let context = LoadContext::new(&runtime).with_limits(limits);
            for outcome in [archive.load(names, &context), archive.load_all(&context)] {
                let error = outcome.expect_err("tighter document policy must reject");
                assert_eq!(error.kind(), IoErrorKind::Limit);
                assert_eq!(error.to_string(), message);
                assert!(log.borrow().is_empty());
                assert_eq!(runtime.memory_diagnostics().takes, takes);
            }
        }

        let relaxed = archive.load(names, &LoadContext::new(&runtime)).unwrap();
        log.borrow_mut().clear();

        let context = LoadContext::new(&runtime).with_limits(policy(20, 3));
        let exact = archive.load(names, &context).unwrap();
        assert_eq!(exact.len(), relaxed.len());
        assert_eq!(bytes_read(&log), names.len());

        for ((name, tensor), (expected_name, expected)) in exact.iter().zip(&relaxed) {
            assert_eq!(name, expected_name);
            assert_eq!(
                tensor.to_vec::<u8>().unwrap(),
                expected.to_vec::<u8>().unwrap()
            );
        }
    }

    for limits in [policy(8, 3), policy(20, 2)] {
        let (reader, log) = Recording::new(bytes.clone());
        let takes = runtime.memory_diagnostics().takes;
        let error = Archive::open_with(reader, &LoadContext::new(&runtime).with_limits(limits))
            .err()
            .expect("tight open must reject");
        assert_eq!(error.kind(), IoErrorKind::Limit);
        assert_eq!(runtime.memory_diagnostics().takes, takes);
        let payload_start = bytes.len() - 2;
        assert!(
            log.borrow()
                .iter()
                .all(|&(start, count)| start as usize + count <= payload_start)
        );
    }

    let (reader, log) = Recording::new(bytes);
    let mut archive = Archive::open_with(
        reader,
        &LoadContext::new(&runtime).with_limits(policy(20, 3)),
    )
    .unwrap();
    log.borrow_mut().clear();

    let loaded = archive.load_all(&LoadContext::new(&runtime)).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].0, name);
    assert_eq!(loaded[0].1.to_vec::<u8>().unwrap(), [7]);
    assert_eq!(loaded[1].0, "x");
    assert_eq!(loaded[1].1.to_vec::<u8>().unwrap(), [9]);
    assert_eq!(bytes_read(&log), 2);
}

#[test]
fn codec_resolution_is_explicit_and_mismatches_are_typed() {
    let runtime = default_runtime().unwrap();
    let tensors = table_tensors(&[binary_support::PORTABLE[9], binary_support::WIDE[0]]);
    let mut bytes = Vec::new();
    write_archive(&mut bytes, &borrowed(&tensors), &ArchiveOptions::default()).unwrap();

    let empty = CodecRegistry::new();
    let none = LoadContext::new(&runtime).with_registry(&empty);

    for names in [&["f32"][..], &["i128"]] {
        let mut archive = Archive::open(Cursor::new(bytes.clone())).unwrap();
        assert_eq!(
            archive.load(names, &none).err().unwrap().kind(),
            IoErrorKind::UnsupportedCodec
        );
    }

    let text = String::from_utf8_lossy(&bytes).into_owned();

    let alter = |from: &str, to: &str| {
        assert!(text.contains(from));
        let mut changed = text.replacen(from, to, 1).into_bytes();
        changed.truncate(bytes.len());
        while changed.len() < bytes.len() {
            changed.push(b' ');
        }
        changed
    };

    let context = LoadContext::new(&runtime);
    // Same-length edits of the manifest: codec version, codec name, wire width.
    for (from, to, kind) in [
        (
            r#"\"version\":\"1.0.0\",\"wire_width\":16"#,
            r#"\"version\":\"2.0.0\",\"wire_width\":16"#,
            IoErrorKind::UnsupportedVersion,
        ),
        (
            r#"\"name\":\"le-i128\""#,
            r#"\"name\":\"le-i129\""#,
            IoErrorKind::UnsupportedCodec,
        ),
        (
            r#"\"wire_width\":16"#,
            r#"\"wire_width\":15"#,
            IoErrorKind::Integrity,
        ),
    ] {
        let outcome = Archive::open(Cursor::new(alter(from, to)))
            .and_then(|mut archive| archive.load(&["i128"], &context));
        let error = outcome.err().unwrap_or_else(|| panic!("accepted {to}"));

        // A changed wire width also changes the declared U8 length relation at open.
        if kind == IoErrorKind::Integrity {
            assert_eq!(error.kind(), IoErrorKind::MalformedData, "{to}");
        } else {
            assert_eq!(error.kind(), kind, "{to}");
        }
    }
}

#[test]
fn custom_codec_round_trips_in_v1_and_is_refused_by_portable_and_by_unregistered_readers() {
    let runtime = padded_runtime();
    let registry = padded_registry();

    let values = [
        Padded {
            tag: 7,
            value: 0xdead_beef,
        },
        Padded { tag: 9, value: 5 },
    ];

    let source = padded_tensor(&runtime, &values);
    let options = ArchiveOptions::new(&registry);

    let mut bytes = Vec::new();
    write_archive(
        &mut bytes,
        &[("point", &source)],
        &options.clone().with_digests(true),
    )
    .unwrap();

    assert_eq!(bytes, {
        let mut again = Vec::new();
        write_archive(
            &mut again,
            &[("point", &source)],
            &options.clone().with_digests(true),
        )
        .unwrap();
        again
    });

    let context = LoadContext::new(&runtime).with_registry(&registry);
    let mut archive = Archive::open(Cursor::new(bytes.clone())).unwrap();

    match archive.entry("point").unwrap().encoding() {
        Encoding::Extended(extended) => assert_eq!(
            (
                extended.codec_name(),
                extended.codec_version(),
                extended.wire_width()
            ),
            ("fields-padded", "1", 5)
        ),
        other => panic!("{other:?}"),
    }

    assert_eq!(archive.entry("point").unwrap().dtype_name(), "test-padded");
    let loaded = archive.load(&["point"], &context).unwrap().pop().unwrap().1;
    assert_eq!(loaded.to_vec::<Padded>().unwrap(), values);

    // Wire bytes equal the independent fixture's.
    assert_eq!(&bytes[bytes.len() - 10..], &hex("07efbeadde0905000000")[..]);

    // The builtin registry does not know the codec; the portable profile cannot hold it.
    let builtin = LoadContext::new(&runtime);
    assert_eq!(
        archive.load(&["point"], &builtin).err().unwrap().kind(),
        IoErrorKind::UnsupportedCodec
    );
    let portable = ArchiveOptions::new(&registry).with_profile(ArchiveProfile::Portable);
    let mut sink = Vec::new();
    assert_eq!(
        write_archive(&mut sink, &[("point", &source)], &portable)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::UnsupportedCodec
    );
    assert!(sink.is_empty());

    // The independent fixture loads through the same registered codec.
    let mut fixture = Archive::open(Cursor::new(binary_support::fixture(
        "v1-custom.safetensors",
    )))
    .unwrap();
    let fixture = fixture.load_all(&context).unwrap().pop().unwrap().1;
    assert_eq!(fixture.to_vec::<Padded>().unwrap(), values);

    // A codec failure late in the stream aborts the save and reports the tensor error.
    let mut late = values.to_vec();
    late.push(Padded { tag: 255, value: 0 });
    let bad = padded_tensor(&runtime, &late);
    assert!(write_archive(&mut Vec::new(), &[("point", &bad)], &options).is_err());
    let _ = PaddedCodec;
}

#[test]
fn default_limits_admit_large_payloads_and_bound_header_structures() {
    // A 100M-parameter F32 model: 400 MB of payload, checked without allocating it.
    let read = Limits::default();
    let f32_dtype = &train_station::F32_DTYPE;
    let extent = read.tensor_extent(&[100_000_000], (f32_dtype, 4)).unwrap();
    assert_eq!(extent.native_bytes(), 400_000_000);
    read.check_document(1 << 40, (0, 1)).unwrap();

    let spec = read.spec();
    assert_eq!(
        (
            spec.rank,
            spec.entries,
            spec.name_bytes,
            spec.metadata_bytes,
            spec.depth
        ),
        (64, 65_536, 4096, 16 << 20, 64)
    );

    let error = read.check_document(0, (0, 65_537)).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::Limit);
    assert_eq!(error.to_string(), "entries limit 65536 exceeded: 65537");

    let error = read.tensor_extent(&[1; 65], (f32_dtype, 4)).err().unwrap();
    assert_eq!(error.to_string(), "rank limit 64 exceeded: 65");

    // Writes share the read policy, so a default write always reads back: data is unbounded and
    // the header structure is bounded exactly as on read.
    let write = ArchiveOptions::default().write_options().limits();
    assert_eq!(write, Limits::default());
    write.check_document(1 << 40, (16 << 20, 1 << 16)).unwrap();
    assert!(write.check_document(0, (16 << 20, (1 << 16) + 1)).is_err());
}
