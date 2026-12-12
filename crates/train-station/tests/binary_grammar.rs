#![cfg(feature = "io")]

//! Version-1 binary archive grammar: the header, range, truncation and bool-byte rejection
//! tables for hand-assembled archives.
mod binary_support;
use std::io::Cursor;

use train_station::default_runtime;
use train_station::io::{
    Archive, ArchiveOptions, Encoding, IoErrorKind, Limits, LimitsSpec, LoadContext, write_archive,
};

use binary_support::recording::{Recording, bytes_read};
use binary_support::{PORTABLE, WIDE, archive, borrowed, hex, kind_of, open, raw, table_tensors};

fn tensor_header(dtype: &str, shape: &str, range: &str) -> String {
    format!(r#""dtype":"{dtype}","shape":{shape},"data_offsets":{range}"#)
}

#[test]
fn malformed_headers_ranges_and_grammar_are_rejected() {
    let first = format!("{{\"a\":{{{}}}", tensor_header("F32", "[2]", "[0,8]"));
    let eight = [0u8; 8];
    let malformed = Some(IoErrorKind::MalformedData);

    // The control archive loads.
    assert_eq!(kind_of(archive(&format!("{first}}}"), &eight)), None);
    let cases: Vec<(&str, Vec<u8>, Option<IoErrorKind>)> = vec![
        (
            "gap",
            archive(
                &format!(
                    "{first},\"b\":{{{}}}}}",
                    tensor_header("F32", "[2]", "[12,20]")
                ),
                &[0; 20],
            ),
            malformed,
        ),
        (
            "overlap",
            archive(
                &format!(
                    "{first},\"b\":{{{}}}}}",
                    tensor_header("F32", "[2]", "[4,12]")
                ),
                &[0; 12],
            ),
            malformed,
        ),
        (
            "leading hole",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[2]", "[4,12]")),
                &[0; 12],
            ),
            malformed,
        ),
        (
            "trailing byte",
            archive(&format!("{first}}}"), &[0; 9]),
            malformed,
        ),
        (
            "short payload",
            archive(&format!("{first}}}"), &[0; 7]),
            malformed,
        ),
        (
            "reversed",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[2]", "[8,0]")),
                &[0; 8],
            ),
            malformed,
        ),
        (
            "length mismatch",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[3]", "[0,8]")),
                &eight,
            ),
            malformed,
        ),
        (
            "negative dimension",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[-2]", "[0,8]")),
                &eight,
            ),
            malformed,
        ),
        (
            "fractional dimension",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[2.0]", "[0,8]")),
                &eight,
            ),
            malformed,
        ),
        (
            "string dimension",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[\"2\"]", "[0,8]")),
                &eight,
            ),
            malformed,
        ),
        (
            "three offsets",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[2]", "[0,8,8]")),
                &eight,
            ),
            malformed,
        ),
        (
            "float offset",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F32", "[2]", "[0,8.0]")),
                &eight,
            ),
            malformed,
        ),
        (
            "overflowing shape",
            archive(
                &format!(
                    "{{\"a\":{{{}}}}}",
                    tensor_header("F32", "[4294967296,4294967296]", "[0,0]")
                ),
                &[],
            ),
            None,
        ),
        (
            "shape overflows u64",
            archive(
                &format!(
                    "{{\"a\":{{{}}}}}",
                    tensor_header("F32", "[18446744073709551616]", "[0,0]")
                ),
                &[],
            ),
            malformed,
        ),
        (
            "repeated name",
            archive(
                &format!(
                    "{first},\"a\":{{{}}}}}",
                    tensor_header("F32", "[2]", "[8,16]")
                ),
                &[0; 16],
            ),
            malformed,
        ),
        (
            "escaped repeated name",
            archive(
                &format!(
                    "{{\"a\":{{{}}},\"\\u0061\":{{{}}}}}",
                    tensor_header("F32", "[2]", "[0,8]"),
                    tensor_header("F32", "[2]", "[8,16]")
                ),
                &[0; 16],
            ),
            malformed,
        ),
        (
            "repeated metadata",
            archive(r#"{"__metadata__":{},"__metadata__":{}}"#, &[]),
            malformed,
        ),
        (
            "repeated member",
            archive(
                &format!(
                    "{{\"a\":{{{},\"dtype\":\"F32\"}}}}",
                    tensor_header("F32", "[2]", "[0,8]")
                ),
                &eight,
            ),
            malformed,
        ),
        (
            "unknown member",
            archive(
                &format!(
                    "{{\"a\":{{{},\"extra\":1}}}}",
                    tensor_header("F32", "[2]", "[0,8]")
                ),
                &eight,
            ),
            malformed,
        ),
        (
            "missing member",
            archive(r#"{"a":{"dtype":"F32","shape":[2]}}"#, &eight),
            malformed,
        ),
        (
            "non-string metadata",
            archive(r#"{"__metadata__":{"k":1}}"#, &[]),
            malformed,
        ),
        (
            "nested metadata",
            archive(r#"{"__metadata__":{"k":{"j":"v"}}}"#, &[]),
            malformed,
        ),
        (
            "repeated metadata key",
            archive(r#"{"__metadata__":{"k":"1","k":"2"}}"#, &[]),
            malformed,
        ),
        ("array header", archive("[]", &[]), malformed),
        (
            "leading space",
            archive(&format!(" {first}}}"), &eight),
            malformed,
        ),
        (
            "tab padding",
            archive(&format!("{first}}}\t"), &eight),
            malformed,
        ),
        (
            "garbage after brace",
            archive(&format!("{first}}}x"), &eight),
            malformed,
        ),
        ("unterminated", archive(&first, &eight), malformed),
        (
            "fp8 dtype",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("F8_E4M3", "[8]", "[0,8]")),
                &eight,
            ),
            Some(IoErrorKind::UnsupportedCodec),
        ),
        (
            "lowercase code",
            archive(
                &format!("{{\"a\":{{{}}}}}", tensor_header("f32", "[2]", "[0,8]")),
                &eight,
            ),
            Some(IoErrorKind::UnsupportedCodec),
        ),
        ("invalid utf8", raw(b"{\"\xff\":{}}", &[]), malformed),
        (
            "header longer than file",
            [100u64.to_le_bytes().to_vec(), b"{}".to_vec()].concat(),
            malformed,
        ),
        (
            "header length max",
            u64::MAX.to_le_bytes().to_vec(),
            Some(IoErrorKind::Limit),
        ),
        (
            "header over format maximum",
            100_000_001u64.to_le_bytes().to_vec(),
            Some(IoErrorKind::Limit),
        ),
        ("seven bytes", vec![0; 7], malformed),
        ("empty input", vec![], malformed),
    ];

    for (label, bytes, want) in cases {
        let got = kind_of(bytes);
        if label == "overflowing shape" {
            assert!(
                matches!(
                    got,
                    Some(IoErrorKind::Limit | IoErrorKind::MalformedData | IoErrorKind::Tensor)
                ),
                "{label}: {got:?}"
            );
        } else {
            assert_eq!(got, want, "{label}");
        }
    }
}

#[test]
fn every_truncation_of_a_valid_archive_is_rejected_without_a_panic() {
    let tensors = table_tensors(&[PORTABLE[0], PORTABLE[9], WIDE[0], WIDE[3]]);
    let mut bytes = Vec::new();
    let options = ArchiveOptions::default().with_digests(true);
    write_archive(&mut bytes, &borrowed(&tensors), &options).unwrap();

    assert_eq!(kind_of(bytes.clone()), None);
    for cut in 0..bytes.len() {
        assert!(
            kind_of(bytes[..cut].to_vec()).is_some(),
            "prefix of {cut} bytes loaded"
        );
    }

    let mut extended = bytes.clone();
    extended.push(0);
    assert_eq!(kind_of(extended), Some(IoErrorKind::MalformedData));
}

#[test]
fn mixed_f32_and_fp8_inspection_and_selection_preserve_supported_entries() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let header = r#"{"weights":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"quantized":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[8,10]}}"#;
    let bytes = archive(header, &hex("0000803f 000000c0 387f"));
    let payload_start = bytes.len() - 10;
    let (reader, log) = Recording::new(bytes);
    let mut archive = Archive::open(reader).unwrap();

    assert_eq!(archive.entries().len(), 2);
    assert_eq!(
        bytes_read(&log),
        payload_start,
        "inspection reads only the header"
    );

    let entry = archive.entry("quantized").unwrap();
    assert_eq!(entry.encoding(), &Encoding::UnsupportedSafetensors);
    assert_eq!(entry.dtype_name(), "F8_E4M3");
    assert_eq!(entry.dtype_version(), "");
    assert_eq!(entry.shape(), [2]);
    assert_eq!(entry.wire_range(), 8..10);

    log.borrow_mut().clear();
    let loaded = archive.load(&["weights"], &context).unwrap();
    assert_eq!(loaded[0].0, "weights");
    assert_eq!(loaded[0].1.to_vec::<f32>().unwrap(), [1.0, -2.0]);
    assert_eq!(*log.borrow(), [(payload_start as u64, 8)]);
    drop(loaded);

    log.borrow_mut().clear();
    let takes = runtime.memory_diagnostics().takes;
    for outcome in [
        archive.load(&["quantized"], &context),
        archive.load(&["weights", "quantized"], &context),
        archive.load_all(&context),
    ] {
        let error = outcome.expect_err("unsupported selection must fail");
        assert_eq!(error.kind(), IoErrorKind::UnsupportedCodec);
        assert!(error.to_string().contains("quantized"));
        assert!(error.to_string().contains("F8_E4M3"));
        assert!(log.borrow().is_empty(), "preflight must not read payloads");
        assert_eq!(runtime.memory_diagnostics().takes, takes);
    }

    let loaded = archive.load(&["weights"], &context).unwrap();
    assert_eq!(loaded[0].1.to_vec::<f32>().unwrap(), [1.0, -2.0]);

    let (reader, log) = Recording::new(binary_support::archive(
        header,
        &hex("0000803f 000000c0 387f"),
    ));
    let strict = LoadContext::new(&runtime).with_required_digests(true);
    let mut archive = Archive::open_with(reader, &strict).unwrap();
    log.borrow_mut().clear();
    let error = archive.load(&["quantized"], &strict).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::UnsupportedCodec);
    assert!(error.to_string().contains("quantized"));
    assert!(error.to_string().contains("F8_E4M3"));
    assert!(log.borrow().is_empty());
}

#[test]
fn invalid_bool_bytes_fail_at_load_and_roll_back_the_batch() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"BOOL","shape":[2],"data_offsets":[4,6]}}"#;
    let bytes = archive(header, &hex("0000803f 0102"));

    let live = runtime.memory_stats().requested_live_bytes();

    let mut archive_ = open(bytes.clone());
    assert_eq!(archive_.load(&["a"], &context).unwrap().len(), 1);
    drop(archive_);

    let mut bad = open(archive(header, &hex("0000803f 0102")));
    let error = bad.load(&["a", "b"], &context).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::MalformedData);
    assert_eq!(
        bad.load_all(&context).err().unwrap().kind(),
        IoErrorKind::MalformedData
    );

    assert_eq!(
        runtime.memory_stats().requested_live_bytes(),
        live,
        "no partial tensor survives"
    );

    // The valid prefix is still loadable on the same reader after the failed batch.
    assert_eq!(bad.load(&["a"], &context).unwrap().len(), 1);
}

#[test]
fn load_context_bounds_metadata_and_empty_headers_before_any_payload_read() {
    let runtime = default_runtime().unwrap();

    let policy = |name_bytes, depth| {
        Limits::try_new(LimitsSpec {
            name_bytes,
            depth,
            ..LimitsSpec::default()
        })
        .unwrap()
    };

    for (header, name_bytes, depth, payload) in [
        (r#"{}"#, 0, 1, &[][..]),
        (r#"{"__metadata__":{}}"#, 0, 2, &[][..]),
        (
            r#"{"__metadata__":{"train_station.sha256":"{}"}}"#,
            20,
            2,
            &[][..],
        ),
        (
            r#"{"__metadata__":{"\u00e9":"{\"nested\":[{\"value\":[]}]}"}}"#,
            2,
            2,
            &[][..],
        ),
        (
            r#"{"":{"dtype":"U8","shape":[],"data_offsets":[0,1]}}"#,
            0,
            3,
            &[7][..],
        ),
    ] {
        let bytes = binary_support::archive(header, payload);
        let (reader, log) = Recording::new(bytes.clone());
        let mut archive = Archive::open_with(
            reader,
            &LoadContext::new(&runtime).with_limits(policy(128, 64)),
        )
        .unwrap();
        log.borrow_mut().clear();
        let takes = runtime.memory_diagnostics().takes;

        let mut rejected = vec![(
            policy(128, depth - 1),
            format!("depth limit {} exceeded: {depth}", depth - 1),
        )];
        if name_bytes != 0 {
            rejected.push((
                policy(name_bytes - 1, depth),
                format!("name_bytes limit {} exceeded: {name_bytes}", name_bytes - 1),
            ));
        }

        for (limits, message) in rejected {
            let context = LoadContext::new(&runtime).with_limits(limits);
            for outcome in [archive.load(&[], &context), archive.load_all(&context)] {
                let error = outcome.expect_err("tighter document policy must reject");
                assert_eq!(error.kind(), IoErrorKind::Limit);
                assert_eq!(error.to_string(), message);
                assert!(log.borrow().is_empty());
                assert_eq!(runtime.memory_diagnostics().takes, takes);
            }

            // Opening streams the header, so a name reports the lower bound it reached.
            let (reader, open_log) = Recording::new(bytes.clone());
            let error = Archive::open_with(reader, &context).err().unwrap();
            assert_eq!(error.kind(), IoErrorKind::Limit);
            let limit = message.split(':').next().unwrap();
            assert!(error.to_string().starts_with(limit), "{error}");
            assert!(
                open_log.borrow().iter().all(|&(start, count)| {
                    start as usize + count <= bytes.len() - payload.len()
                })
            );
            assert_eq!(runtime.memory_diagnostics().takes, takes);
        }

        let exact = policy(name_bytes, depth);
        let context = LoadContext::new(&runtime).with_limits(exact);
        assert!(archive.load(&[], &context).unwrap().is_empty());
        assert!(log.borrow().is_empty());

        let expected = archive.load_all(&LoadContext::new(&runtime)).unwrap();
        log.borrow_mut().clear();
        let loaded = archive.load_all(&context).unwrap();
        assert_eq!(loaded.len(), expected.len());
        assert_eq!(bytes_read(&log), payload.len());

        for ((name, tensor), (expected_name, expected)) in loaded.iter().zip(&expected) {
            assert_eq!(name, expected_name);
            assert_eq!(
                tensor.to_vec::<u8>().unwrap(),
                expected.to_vec::<u8>().unwrap()
            );
        }

        assert!(Archive::open_with(Cursor::new(bytes), &context).is_ok());
    }
}
