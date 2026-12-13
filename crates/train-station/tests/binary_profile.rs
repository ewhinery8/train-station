#![cfg(feature = "io")]

//! Version-1 binary archive profile: the marker, manifest, digest declarations, writer request
//! checks, header maximum and inspection-only range checks.
mod binary_support;
mod json_support;
use std::io::Cursor;

use train_station::io::{
    Archive, ArchiveOptions, Encoding, IoErrorKind, Limits, LimitsSpec, LoadContext,
    ProfileRequirement, WriteOptions, write_archive,
};
use train_station::{Tensor, default_runtime};

use binary_support::{archive, from_wire, hex, kind_of};

fn safetensors_blob(metadata: &str, tensors: &str, payload: &[u8]) -> Vec<u8> {
    archive(
        &format!("{{\"__metadata__\":{{{metadata}}},{tensors}}}"),
        payload,
    )
}

fn manifest(entries: &str) -> String {
    let text = format!("{{\"version\":1,\"entries\":{{{entries}}}}}");
    format!("\"train_station.manifest\":{}", json_support::quote(&text))
}

const MARKER: &str = r#""train_station.profile":"1""#;
const WIDE_ENTRY: &str = r#""w":{"dtype":{"name":"i128","version":"1.0.0"},"shape":[1],"codec":{"name":"le-i128","version":"1.0.0","wire_width":16}}"#;
const WIDE_TENSOR: &str = r#""w":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}"#;

#[test]
fn profile_marker_manifest_versions_and_orphans() {
    let sixteen = [1u8; 16];
    let good = safetensors_blob(
        &format!("{MARKER},{}", manifest(WIDE_ENTRY)),
        WIDE_TENSOR,
        &sixteen,
    );
    assert_eq!(kind_of(good.clone()), None);

    let bad = |metadata: String, tensors: &str, payload: &[u8]| {
        kind_of(safetensors_blob(&metadata, tensors, payload))
    };

    let malformed = Some(IoErrorKind::MalformedData);
    let unsupported = Some(IoErrorKind::UnsupportedVersion);
    let entries = manifest(WIDE_ENTRY);

    assert_eq!(
        bad(MARKER.into(), WIDE_TENSOR, &sixteen),
        malformed,
        "marker without manifest"
    );
    assert_eq!(
        bad(entries.clone(), WIDE_TENSOR, &sixteen),
        malformed,
        "manifest without marker"
    );
    assert_eq!(
        bad(
            format!("\"train_station.profile\":\"2\",{entries}"),
            WIDE_TENSOR,
            &sixteen
        ),
        unsupported
    );
    assert_eq!(
        bad(
            format!("\"train_station.profile\":\"\",{entries}"),
            WIDE_TENSOR,
            &sixteen
        ),
        unsupported
    );

    let version2 = format!(
        "{MARKER},\"train_station.manifest\":{}",
        json_support::quote(r#"{"version":2,"entries":{"future":true}}"#)
    );
    assert_eq!(bad(version2, WIDE_TENSOR, &sixteen), unsupported);

    for text in [
        r#"{"entries":{}}"#,
        r#"{"version":"1","entries":{}}"#,
        r#"{"version":1,"entries":{},"extra":1}"#,
        r#"{"version":1,"version":1,"entries":{}}"#,
        r#"{"version":1}"#,
        r#"[]"#,
        r#"{"version":1,"entries":[]}"#,
    ] {
        let metadata = format!(
            "{MARKER},\"train_station.manifest\":{}",
            json_support::quote(text)
        );
        assert_eq!(bad(metadata, WIDE_TENSOR, &sixteen), malformed, "{text}");
    }

    let tamper = |find: &str, replace: &str| {
        let manifest = manifest(&WIDE_ENTRY.replace(find, replace));
        bad(format!("{MARKER},{manifest}"), WIDE_TENSOR, &sixteen)
    };

    assert_eq!(
        tamper("\"shape\":[1]", "\"shape\":[2]"),
        malformed,
        "length disagrees with U8"
    );
    assert_eq!(tamper("\"wire_width\":16", "\"wire_width\":0"), malformed);
    assert_eq!(
        tamper(
            "\"name\":\"i128\",\"version\":\"1.0.0\"}",
            "\"name\":\"f32\",\"version\":\"1.0.0\"}"
        ),
        malformed,
        "native dtype extended"
    );
    assert_eq!(
        tamper("\"shape\":[1]", "\"shape\":[1],\"shape\":[1]"),
        malformed
    );
    assert_eq!(tamper("\"codec\"", "\"extra\":1,\"codec\""), malformed);

    // A repeated manifest entry name is rejected by decoded key.
    let twice = manifest(&format!("{WIDE_ENTRY},{WIDE_ENTRY}"));
    assert_eq!(
        bad(format!("{MARKER},{twice}"), WIDE_TENSOR, &sixteen),
        malformed
    );

    // Manifest entry without a physical tensor, and a physical tensor of the wrong type.
    let orphan = manifest(&format!(
        "{WIDE_ENTRY},{}",
        WIDE_ENTRY.replacen("\"w\"", "\"ghost\"", 1)
    ));
    assert_eq!(
        bad(format!("{MARKER},{orphan}"), WIDE_TENSOR, &sixteen),
        malformed
    );

    let not_u8 = r#""w":{"dtype":"I8","shape":[16],"data_offsets":[0,16]}"#;
    assert_eq!(
        bad(format!("{MARKER},{entries}"), not_u8, &sixteen),
        malformed
    );
    assert_eq!(
        bad(
            format!("{MARKER},\"train_station.future\":\"x\",{entries}"),
            WIDE_TENSOR,
            &sixteen
        ),
        malformed
    );

    // Stripped metadata is plain safetensors of opaque bytes: accepted unless profile is required.
    let stripped = safetensors_blob("", WIDE_TENSOR, &sixteen);
    assert_eq!(kind_of(stripped.clone()), None);
    let runtime = default_runtime().unwrap();
    let strict =
        LoadContext::new(&runtime).with_required_profile(ProfileRequirement::TrainStationV1);
    assert!(Archive::open_with(Cursor::new(stripped.clone()), &strict).is_err());
    assert!(Archive::open_with(Cursor::new(good.clone()), &strict).is_ok());
    let portable_only =
        LoadContext::new(&runtime).with_required_profile(ProfileRequirement::Portable);
    assert!(Archive::open_with(Cursor::new(good), &portable_only).is_err());

    // A load checks the requirement of its own context too.
    let mut archive = Archive::open(Cursor::new(stripped)).unwrap();
    assert_eq!(
        archive.load_all(&strict).err().unwrap().kind(),
        IoErrorKind::MalformedData
    );
}

#[test]
fn digest_declarations_are_structurally_validated_for_every_entry() {
    let payload = hex("0000803f");
    let tensor = r#""a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    let digest = "\"train_station.sha256\"";
    let right = "{\"a\":\"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37\"}";

    let only = |text: &str| {
        safetensors_blob(
            &format!("{digest}:{}", json_support::quote(text)),
            tensor,
            &payload,
        )
    };

    // The declared digest is that of the two-element payload, not of this four-byte one.
    assert_eq!(kind_of(only(right)), Some(IoErrorKind::Integrity));

    let malformed = Some(IoErrorKind::MalformedData);
    for text in [
        r#"{"ghost":"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37"}"#,
        r#"{"a":"B9C80B5ADECA450753A16950C3CC655D271F7BEF7A485BC83F112B72FEF21D37"}"#,
        r#"{"a":"b9c8"}"#,
        r#"{"a":"zzc80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37"}"#,
        r#"{"a":1}"#,
        r#"{"a":"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37","a":"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37"}"#,
        r#"[]"#,
        r#"not json"#,
    ] {
        assert_eq!(kind_of(only(text)), malformed, "{text}");
    }
}

#[test]
fn writer_rejects_reserved_duplicate_and_oversized_requests_before_any_byte() {
    let one = from_wire("f32", &[1], &hex("0000803f"));
    let mut fields = train_station::io::ApplicationFields::new();

    for key in [
        "train_station.profile",
        "train_station.manifest",
        "train_station.sha256",
        "train_station.anything",
    ] {
        assert_eq!(
            fields.insert(key, "x").unwrap_err().kind(),
            IoErrorKind::MalformedData
        );
    }

    assert!(fields.insert("train_station", "ok").is_ok());
    assert_eq!(
        fields.insert("train_station", "again").unwrap(),
        Some("ok".to_owned())
    );
    let options = ArchiveOptions::default();

    let attempt = |entries: &[(&str, &Tensor)], options: &ArchiveOptions<'_>| {
        let mut sink = Vec::new();
        let result = write_archive(&mut sink, entries, options);
        assert!(sink.is_empty(), "nothing written on rejection");
        result.unwrap_err().kind()
    };
    assert_eq!(
        attempt(&[("x", &one), ("x", &one)], &options),
        IoErrorKind::MalformedData
    );

    let bytes = from_wire("u8", &[1], &[1]);
    assert_eq!(
        attempt(&[("x", &one), ("x", &bytes)], &options),
        IoErrorKind::MalformedData,
        "repeated name across element widths"
    );
    assert_eq!(
        attempt(&[("__metadata__", &one)], &options),
        IoErrorKind::MalformedData
    );

    let limits = |spec: LimitsSpec| {
        ArchiveOptions::default()
            .with_write_options(WriteOptions::new(Limits::try_new(spec).unwrap()))
    };
    let base = LimitsSpec::default();

    assert_eq!(
        attempt(
            &[("x", &one)],
            &limits(LimitsSpec {
                name_bytes: 0,
                ..base
            })
        ),
        IoErrorKind::Limit
    );
    assert_eq!(
        attempt(
            &[("x", &one), ("y", &one)],
            &limits(LimitsSpec { entries: 1, ..base })
        ),
        IoErrorKind::Limit
    );
    assert_eq!(
        attempt(
            &[("x", &one)],
            &limits(LimitsSpec {
                metadata_bytes: 16,
                ..base
            })
        ),
        IoErrorKind::Limit
    );
    assert_eq!(
        attempt(
            &[("x", &one)],
            &limits(LimitsSpec {
                encoded_bytes: 8,
                ..base
            })
        ),
        IoErrorKind::Limit
    );
    assert_eq!(
        attempt(
            &[("x", &one)],
            &limits(LimitsSpec {
                tensor_bytes: 3,
                ..base
            })
        ),
        IoErrorKind::Limit
    );
    assert_eq!(
        attempt(&[("x", &one)], &limits(LimitsSpec { rank: 0, ..base })),
        IoErrorKind::Limit
    );

    let mut big = train_station::io::ApplicationFields::new();
    big.insert("k", "v".repeat(100)).unwrap();
    assert_eq!(
        attempt(
            &[("x", &one)],
            &limits(LimitsSpec {
                metadata_bytes: 100,
                ..base
            })
            .with_application(big)
        ),
        IoErrorKind::Limit
    );
}

#[test]
fn the_format_header_maximum_holds_even_when_policy_allows_more() {
    let huge = Limits::try_new(LimitsSpec {
        metadata_bytes: 1 << 30,
        encoded_bytes: 1 << 31,
        ..LimitsSpec::default()
    })
    .unwrap();

    // A declared length over 100,000,000 is a limit error, not a truncation.
    let declared = 100_000_001u64.to_le_bytes().to_vec();
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime).with_limits(huge);
    let error = Archive::open_with(Cursor::new(declared), &context)
        .err()
        .unwrap();
    assert_eq!(error.kind(), IoErrorKind::Limit);
    assert_eq!(
        error.to_string(),
        "safetensors header_bytes limit 100000000 exceeded: 100000001"
    );

    // The writer refuses to produce such a header.
    let one = from_wire("f32", &[1], &hex("0000803f"));
    let mut fields = train_station::io::ApplicationFields::new();
    fields.insert("k", "x".repeat(100_000_000)).unwrap();
    let options = ArchiveOptions::default()
        .with_write_options(WriteOptions::new(huge))
        .with_application(fields);

    let mut sink = Vec::new();
    let error = write_archive(&mut sink, &[("x", &one)], &options).unwrap_err();
    assert_eq!(error.kind(), IoErrorKind::Limit);
    assert!(sink.is_empty());
}

#[test]
fn inspection_alone_rejects_ranges_that_disagree_with_shape_and_dtype() {
    // Opening validates structure without any payload read or load attempt.
    let eight = [0u8; 8];

    for (label, header) in [
        (
            "shape larger than range",
            r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
        ),
        (
            "shape smaller than range",
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}"#,
        ),
        (
            "dtype wider than range",
            r#"{"a":{"dtype":"F64","shape":[2],"data_offsets":[0,8]}}"#,
        ),
    ] {
        let opened = Archive::open(Cursor::new(archive(header, &eight)));
        assert_eq!(
            opened.err().map(|error| error.kind()),
            Some(IoErrorKind::MalformedData),
            "{label}"
        );
    }
}

#[test]
fn unsupported_safetensors_codes_keep_shape_and_range_validation_at_open() {
    for (code, shape, length) in [
        ("F4", "[2]", 1),
        ("F6_E2M3", "[4]", 3),
        ("F6_E3M2", "[4]", 3),
        ("F8_E4M3", "[]", 1),
        ("F8_E5M2", "[]", 1),
        ("F8_E8M0", "[]", 1),
        ("F8_E4M3FNUZ", "[]", 1),
        ("F8_E5M2FNUZ", "[]", 1),
    ] {
        for (shape, length) in [(shape, length), ("[0]", 0)] {
            let header = format!(
                r#"{{"a":{{"dtype":"{code}","shape":{shape},"data_offsets":[0,{length}]}}}}"#
            );

            let opened = Archive::open(Cursor::new(archive(&header, &vec![0; length]))).unwrap();

            let entry = opened.entry("a").unwrap();
            assert_eq!(entry.encoding(), &Encoding::UnsupportedSafetensors);
            assert_eq!(entry.dtype_name(), code);
        }
    }

    for (code, shape, length, kind) in [
        ("F8_E4M3", "[2]", 1, IoErrorKind::MalformedData),
        ("F4", "[1]", 1, IoErrorKind::MalformedData),
        ("F6_E2M3", "[1]", 1, IoErrorKind::MalformedData),
        ("F6_E3M2", "[2]", 1, IoErrorKind::MalformedData),
        ("F8_E4M3", "[2147483648,2147483648]", 0, IoErrorKind::Limit),
        ("UNKNOWN", "[1]", 1, IoErrorKind::UnsupportedCodec),
    ] {
        let header =
            format!(r#"{{"a":{{"dtype":"{code}","shape":{shape},"data_offsets":[0,{length}]}}}}"#);

        let error = Archive::open(Cursor::new(archive(&header, &vec![0; length])))
            .err()
            .expect("invalid or unknown dtype must fail inspection");

        assert_eq!(error.kind(), kind, "{code}/{shape}");
    }
}
