#![cfg(feature = "io")]

//! Version-1 binary archive format: permanent fixtures, exact round trips in both profiles,
//! deterministic layout and the header/profile grammar's rejection table.
mod binary_support;
use std::io::Cursor;

use train_station::io::{
    ArchiveOptions, ArchiveProfile, Encoding, IoErrorKind, LoadContext, SafetensorsDtype, TensorIo,
    write_archive,
};
use train_station::{Tensor, default_runtime};

use binary_support::{
    PORTABLE, Row, WIDE, archive, borrowed, fixture, from_wire, hex, open, table_tensors, to_hex,
    wire_of,
};

fn all(rows: &[Row]) -> Vec<(&'static str, Tensor)> {
    table_tensors(rows)
}

fn expect(entries: Vec<(String, Tensor)>, rows: &[Row]) {
    assert_eq!(entries.len(), rows.len());
    for &(name, dtype, shape, text) in rows {
        let (_, tensor) = entries.iter().find(|(known, _)| known == name).unwrap();
        assert_eq!(tensor.shape(), shape, "{name}");
        assert_eq!(tensor.dtype().name(), dtype, "{name}");
        assert_eq!(to_hex(&wire_of(tensor)), to_hex(&hex(text)), "{name}");
    }
}

#[test]
fn permanent_fixtures_load_independently_of_the_writer() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    let mut portable = open(fixture("portable-all.safetensors"));
    assert_eq!(portable.metadata().profile(), ArchiveProfile::Portable);
    assert_eq!(
        portable.metadata().application().get("note"),
        Some("portable")
    );
    assert_eq!(portable.metadata().application().get("zeta"), Some("last"));
    assert!(
        portable
            .entries()
            .iter()
            .all(|entry| matches!(entry.encoding(), Encoding::Safetensors(_)))
    );
    let entry = portable.entry("f64").unwrap();
    assert_eq!(
        (entry.dtype_name(), entry.shape(), entry.wire_bytes()),
        ("f64", &[3usize][..], 24)
    );
    assert_eq!(
        entry.encoding(),
        &Encoding::Safetensors(SafetensorsDtype::F64)
    );
    expect(portable.load_all(&context).unwrap(), PORTABLE);

    let mut full = open(fixture("v1-all.safetensors"));
    assert_eq!(full.metadata().profile(), ArchiveProfile::TrainStationV1);
    assert_eq!(full.metadata().application().get("stage"), Some("fixture"));
    let wide = full.entry("c128").unwrap();
    assert_eq!(
        (wide.dtype_name(), wide.shape(), wide.wire_bytes()),
        ("c128", &[1usize][..], 16)
    );

    match wide.encoding() {
        Encoding::Extended(extended) => assert_eq!(
            (
                extended.codec_name(),
                extended.codec_version(),
                extended.wire_width()
            ),
            ("le-c128", "1.0.0", 16)
        ),
        other => panic!("expected an extended entry, got {other:?}"),
    }

    let every: Vec<Row> = PORTABLE.iter().chain(WIDE).copied().collect();
    expect(full.load_all(&context).unwrap(), &every);

    let mut plain = open(fixture("v1-empty-manifest.safetensors"));
    assert_eq!(plain.metadata().profile(), ArchiveProfile::TrainStationV1);
    assert_eq!(plain.entries().len(), 3);
    let names: Vec<_> = plain.entries().iter().map(|entry| entry.name()).collect();
    assert_eq!(names, ["empty", "f32", "scalar"]);
    let rows: Vec<Row> = ["f32", "scalar", "empty"]
        .iter()
        .map(|name| *PORTABLE.iter().find(|row| row.0 == *name).unwrap())
        .collect();
    expect(plain.load_all(&context).unwrap(), &rows);

    let mut digests = open(fixture("v1-digests.safetensors"));
    assert_eq!(digests.metadata().digests().len(), 4);
    let empty = digests.entry("empty").unwrap();
    assert_eq!(
        to_hex(empty.sha256().unwrap()),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let rows: Vec<Row> = PORTABLE
        .iter()
        .chain(WIDE)
        .filter(|row| ["f32", "i128", "empty", "wide_empty"].contains(&row.0))
        .copied()
        .collect();
    expect(digests.load_all(&context).unwrap(), &rows);

    let mut none = open(fixture("empty-archive.safetensors"));
    assert!(none.entries().is_empty() && none.metadata().application().is_empty());
    assert!(none.load_all(&context).unwrap().is_empty());
    assert!(none.load(&[], &context).unwrap().is_empty());
}

#[test]
fn every_builtin_round_trips_bit_exactly_in_both_profiles() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let every: Vec<Row> = PORTABLE.iter().chain(WIDE).copied().collect();
    let tensors = all(&every);
    let mut bytes = Vec::new();
    write_archive(&mut bytes, &borrowed(&tensors), &ArchiveOptions::default()).unwrap();
    let mut archive = open(bytes);
    assert_eq!(archive.metadata().profile(), ArchiveProfile::TrainStationV1);

    for name in ["i128", "u128", "c128", "wide_empty"] {
        assert!(
            matches!(
                archive.entry(name).unwrap().encoding(),
                Encoding::Extended(_)
            ),
            "{name}"
        );
    }

    for name in ["f32", "bool", "c64", "bf16"] {
        assert!(
            matches!(
                archive.entry(name).unwrap().encoding(),
                Encoding::Safetensors(_)
            ),
            "{name}"
        );
    }

    expect(archive.load_all(&context).unwrap(), &every);

    // Portable: only native codes; the wide types fail before any byte is produced.
    let portable = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);
    let narrow = all(PORTABLE);
    let mut bytes = Vec::new();
    write_archive(&mut bytes, &borrowed(&narrow), &portable).unwrap();
    let mut archive = open(bytes);
    assert_eq!(archive.metadata().profile(), ArchiveProfile::Portable);
    assert!(archive.metadata().application().is_empty());
    expect(archive.load_all(&context).unwrap(), PORTABLE);
    for wide in WIDE {
        let tensors = all(&[PORTABLE[0], *wide]);
        let mut sink = Vec::new();
        let error = write_archive(&mut sink, &borrowed(&tensors), &portable).unwrap_err();
        assert_eq!(error.kind(), IoErrorKind::UnsupportedCodec, "{}", wide.0);
        assert!(sink.is_empty(), "no byte reaches the destination");
        assert_eq!(
            tensors[1].1.to_binary(&portable).unwrap_err().kind(),
            IoErrorKind::UnsupportedCodec
        );
    }
}

#[test]
fn single_tensor_conventions_and_in_memory_paths_share_one_encoding() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let tensor = from_wire("f32", &[2], &hex("00000080 4523c17f"));
    let options = ArchiveOptions::default();
    let bytes = tensor.to_binary(&options).unwrap();
    let mut streamed = Vec::new();
    tensor.write_binary(&mut streamed, &options).unwrap();
    assert_eq!(bytes, streamed);

    // The header is byte-for-byte what the specification and this crate's schema require.
    let header = concat!(
        r#"{"__metadata__":{"train_station.manifest":"{\"version\":1,\"entries\":{}}","#,
        r#""train_station.profile":"1"},"tensor":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#
    );
    assert_eq!(bytes, archive(header, &hex("00000080 4523c17f")));
    assert_eq!(bytes.len() % 8, 0);

    let loaded = Tensor::from_binary(&bytes, &context).unwrap();
    assert_eq!(wire_of(&loaded), hex("00000080 4523c17f"));
    assert_eq!(
        wire_of(&Tensor::read_binary(Cursor::new(bytes.clone()), &context).unwrap()),
        wire_of(&tensor)
    );

    // Exactly one entry named `tensor`.
    let other = from_wire("f32", &[1], &hex("0000803f"));
    let mut two = Vec::new();
    write_archive(&mut two, &[("tensor", &other), ("zeta", &other)], &options).unwrap();
    assert_eq!(
        Tensor::from_binary(&two, &context).err().unwrap().kind(),
        IoErrorKind::MalformedData
    );

    let mut renamed = Vec::new();
    write_archive(&mut renamed, &[("weights", &other)], &options).unwrap();
    assert_eq!(
        Tensor::from_binary(&renamed, &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );

    // Portable output has no reserved fields at all.
    let portable = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);
    let plain = other.to_binary(&portable).unwrap();
    assert_eq!(
        plain,
        archive(
            r#"{"tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &hex("0000803f")
        )
    );
}

#[test]
fn digest_field_is_deterministic_hex_over_the_exact_wire_bytes() {
    let tensor = from_wire("f32", &[2], &hex("0000803f 00000040"));
    let empty = from_wire("u8", &[0], &[]);
    let options = ArchiveOptions::default()
        .with_profile(ArchiveProfile::Portable)
        .with_digests(true);

    let bytes = {
        let mut out = Vec::new();
        write_archive(&mut out, &[("b", &tensor), ("a", &empty)], &options).unwrap();
        out
    };

    let header = concat!(
        r#"{"__metadata__":{"train_station.sha256":"{\"a\":\"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\","#,
        r#"\"b\":\"b9c80b5adeca450753a16950c3cc655d271f7bef7a485bc83f112b72fef21d37\"}"},"#,
        r#""b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"U8","shape":[0],"data_offsets":[8,8]}}"#
    );
    assert_eq!(bytes, archive(header, &hex("0000803f 00000040")));

    // The seekable (single-traversal) route and the generic (two-pass) route agree.
    assert_eq!(tensor.to_binary(&options).unwrap(), {
        let mut out = Vec::new();
        tensor.write_binary(&mut out, &options).unwrap();
        out
    });
}

#[test]
fn ordering_alignment_and_input_order_independence() {
    let sources = [
        ("a", "u8", &[3usize][..], "010203"),
        ("b", "f64", &[1], "000000000000f03f"),
        ("c", "f32", &[1], "0000803f"),
        ("d", "f64", &[1], "0000000000000040"),
        ("e", "i16", &[1], "0100"),
        ("f", "i128", &[1], "01000000000000000000000000000000"),
        ("g", "u128", &[1], "02000000000000000000000000000000"),
    ];
    let tensors = table_tensors(&sources);
    let options = ArchiveOptions::default();

    let forward = {
        let mut out = Vec::new();
        write_archive(&mut out, &borrowed(&tensors), &options).unwrap();
        out
    };

    let mut reversed = borrowed(&tensors);
    reversed.reverse();
    let mut backward = Vec::new();
    write_archive(&mut backward, &reversed, &options).unwrap();

    assert_eq!(forward, backward, "input order does not change the bytes");
    let archive = open(forward);

    // Payload order is descending element width, then ascending name; extended entries are U8.
    let order: Vec<_> = archive.entries().iter().map(|entry| entry.name()).collect();
    assert_eq!(order, ["b", "d", "c", "e", "a", "f", "g"]);

    let mut cursor = 0;
    for entry in archive.entries() {
        assert_eq!(entry.wire_range().start, cursor);
        cursor = entry.wire_range().end;
        if let Encoding::Safetensors(code) = entry.encoding() {
            assert_eq!(
                entry.wire_range().start % code.width(),
                0,
                "{}",
                entry.name()
            );
        }
    }
}

#[test]
fn strided_broadcast_sliced_and_wide_views_save_logical_values() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    let base = Tensor::from_iter(
        (0..12).map(|index| {
            if index == 1 {
                f32::from_bits(0x7fc12345)
            } else if index == 2 {
                -0.0
            } else {
                index as f32
            }
        }),
        &[3, 4],
    )
    .unwrap();
    let transposed = base.transpose(0, 1).unwrap();

    let broadcast = Tensor::from_slice(&[1.5f32, -2.5])
        .unwrap()
        .expand(&[3, 2])
        .unwrap();

    let wide = from_wire(
        "i128",
        &[2, 3],
        &hex(&"01000000000000000000000000000080 ".repeat(6)),
    )
    .transpose(0, 1)
    .unwrap();

    let sources = [
        ("transposed", &transposed),
        ("broadcast", &broadcast),
        ("wide", &wide),
    ];

    for digests in [false, true] {
        let options = ArchiveOptions::default().with_digests(digests);
        let mut bytes = Vec::new();
        write_archive(&mut bytes, &sources, &options).unwrap();
        let mut archive = open(bytes);
        let loaded = archive.load_all(&context).unwrap();
        for (name, tensor) in &sources {
            let (_, got) = loaded.iter().find(|(known, _)| known == name).unwrap();
            assert_eq!(got.shape(), tensor.shape(), "{name}");
            assert_eq!(wire_of(got), wire_of(tensor), "{name} digests={digests}");
        }
    }

    // A packed contiguous export and a gathered export of equal values give equal bytes.
    let packed = transposed.contiguous().unwrap();
    assert_eq!(
        transposed.to_binary(&ArchiveOptions::default()).unwrap(),
        packed.to_binary(&ArchiveOptions::default()).unwrap()
    );
}
