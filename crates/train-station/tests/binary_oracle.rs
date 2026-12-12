#![cfg(feature = "io")]

//! Upstream safetensors interoperability and independent Train Station profile checks.
//! Both Python oracles ship inside this crate; no workspace-relative files are required.
// The skipped/ran lines are printed to stdout.
#![allow(clippy::print_stdout)]
mod binary_support;
use std::ffi::OsString;
use std::io::Cursor;
use std::path::Path;
use std::process::{Command, Output};

use train_station::default_runtime;
use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, JsonValue, Limits, LoadContext, save_archive,
};

use binary_support::{
    PORTABLE, Padded, Row, WIDE, archive, borrowed, fixture, from_wire, hex, padded_registry,
    padded_runtime, padded_tensor, requires_grad_fixture, scratch, table_tensors, to_hex, width,
    wire_of,
};

fn python() -> OsString {
    std::env::var_os("TS_SAFETENSORS_PYTHON").unwrap_or_else(|| "python3".into())
}

fn required() -> bool {
    std::env::var("TS_REQUIRE_SAFETENSORS_ORACLE").is_ok_and(|value| value == "1")
}

fn python_available() -> bool {
    let available = Command::new(python())
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());

    assert!(
        available || !required(),
        "required safetensors oracle interpreter unavailable"
    );

    available
}

fn run_script(script: &str, arguments: &[&Path]) -> Output {
    Command::new(python())
        .arg("-I")
        .arg(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/binary_support")
                .join(script),
        )
        .args(arguments)
        .output()
        .unwrap()
}

fn run(arguments: &[&Path]) -> (bool, String) {
    let output = run_script("spec_oracle.py", arguments);
    let text = if output.status.success() {
        String::from_utf8_lossy(&output.stdout).into_owned()
    } else {
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    (output.status.success(), text)
}

fn read(path: &Path) -> JsonValue {
    let (accepted, text) = run(&[Path::new("read"), path]);
    assert!(accepted, "oracle rejected {}: {text}", path.display());
    JsonValue::read(text.as_bytes(), Limits::default()).unwrap()
}

#[test]
fn independent_reader_accepts_what_the_crate_writes_and_the_crate_reads_what_it_writes() {
    if !python_available() {
        println!("oracle exchange: skipped (python3 unavailable)");
        return;
    }

    let directory = scratch("oracle");
    let every: Vec<Row> = PORTABLE.iter().chain(WIDE).copied().collect();

    let cases: Vec<(&str, Vec<Row>, ArchiveOptions<'static>, &str)> = vec![
        (
            "portable",
            PORTABLE.to_vec(),
            ArchiveOptions::default().with_profile(ArchiveProfile::Portable),
            "portable",
        ),
        (
            "portable-digests",
            PORTABLE.to_vec(),
            ArchiveOptions::default()
                .with_profile(ArchiveProfile::Portable)
                .with_digests(true),
            "portable",
        ),
        (
            "v1",
            every.clone(),
            ArchiveOptions::default(),
            "train_station_v1",
        ),
        (
            "v1-digests",
            every,
            ArchiveOptions::default().with_digests(true),
            "train_station_v1",
        ),
        (
            "v1-narrow",
            PORTABLE.to_vec(),
            ArchiveOptions::default().with_digests(true),
            "train_station_v1",
        ),
    ];

    for (label, rows, options, profile) in cases {
        let tensors = table_tensors(&rows);
        let path = directory.join(format!("{label}.safetensors"));
        save_archive(&path, &borrowed(&tensors), &options).unwrap();

        let described = read(&path);
        assert_eq!(described["profile"].as_str(), Some(profile), "{label}");
        let entries = described["entries"].as_object().unwrap();
        assert_eq!(entries.len(), rows.len(), "{label}");

        for (name, dtype, shape, text) in rows {
            let entry = &entries[name];
            assert_eq!(
                entry["wire_hex"].as_str(),
                Some(to_hex(&hex(text)).as_str()),
                "{label}/{name}"
            );
            assert_eq!(
                entry["logical_dtype"].as_str(),
                Some(dtype),
                "{label}/{name}"
            );
            assert_eq!(
                entry["logical_shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>(),
                shape,
                "{label}/{name}"
            );

            let extended = WIDE.iter().any(|wide| wide.0 == name)
                && options.profile() == ArchiveProfile::TrainStationV1;
            assert_eq!(
                entry["extended"].as_bool(),
                Some(extended),
                "{label}/{name}"
            );
            assert_eq!(
                entry["digest_verified"].as_bool().unwrap_or(false),
                options.digests(),
                "{label}/{name}"
            );
            if extended {
                assert_eq!(
                    entry["physical_dtype"].as_str(),
                    Some("U8"),
                    "{label}/{name}"
                );
            }
        }
    }

    // Application metadata and a custom-codec entry.
    let runtime = padded_runtime();
    let registry = padded_registry();

    let source = padded_tensor(
        &runtime,
        &[
            Padded {
                tag: 7,
                value: 0xdead_beef,
            },
            Padded { tag: 9, value: 5 },
        ],
    );

    let mut fields = train_station::io::ApplicationFields::new();
    fields
        .insert("app.note", "caf\u{e9} \"quoted\" \\ \n done")
        .unwrap();

    let options = ArchiveOptions::new(&registry)
        .with_application(fields)
        .with_digests(true);

    let path = directory.join("custom.safetensors");
    save_archive(&path, &[("point", &source)], &options).unwrap();
    let described = read(&path);

    assert_eq!(
        described["application"]["app.note"].as_str(),
        Some("caf\u{e9} \"quoted\" \\ \n done")
    );
    assert_eq!(
        described["entries"]["point"]["wire_hex"].as_str(),
        Some("07efbeadde0905000000")
    );
    assert_eq!(
        described["entries"]["point"]["codec"]["name"].as_str(),
        Some("fields-padded")
    );

    // Entries that require gradients are listed for the reader in either profile.
    for (label, profile) in [
        ("v1-requires-grad", ArchiveProfile::TrainStationV1),
        ("portable-requires-grad", ArchiveProfile::Portable),
    ] {
        let tensors: Vec<_> = table_tensors(&PORTABLE[9..])
            .into_iter()
            .map(|(name, tensor)| match name {
                "f32" | "bf16" => (name, tensor.requires_grad(true).unwrap()),
                _ => (name, tensor),
            })
            .collect();
        let path = directory.join(format!("{label}.safetensors"));
        let options = ArchiveOptions::default().with_profile(profile);
        save_archive(&path, &borrowed(&tensors), &options).unwrap();

        let described = read(&path);
        for (name, tensor) in &tensors {
            assert_eq!(
                described["entries"][*name]["requires_grad"].as_bool(),
                Some(tensor.tracks_grad()),
                "{label}/{name}"
            );
        }
    }

    // Reverse direction: the independent writer's files are byte-identical to the committed
    // permanent fixtures and load through the crate.
    let produced = scratch("oracle-write");
    let (accepted, _) = run(&[Path::new("write"), &produced]);
    assert!(accepted);

    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    for name in [
        "portable-all",
        "v1-all",
        "v1-empty-manifest",
        "v1-digests",
        "v1-custom",
        "empty-archive",
        "v1-requires-grad",
        "portable-requires-grad",
    ] {
        let file = format!("{name}.safetensors");
        let bytes = std::fs::read(produced.join(&file)).unwrap();
        let committed = if name.ends_with("requires-grad") {
            requires_grad_fixture(&file)
        } else {
            fixture(&file)
        };
        assert_eq!(bytes, committed, "{file} is reproducible from the oracle");

        if name != "v1-custom" {
            let mut archive = Archive::open(Cursor::new(bytes), Limits::default()).unwrap();
            let loaded = archive.load_all(&context).unwrap();
            assert_eq!(loaded.len(), archive.entries().len(), "{file}");
        }
    }

    println!("oracle exchange: ran (5 + 1 + 2 crate-written, 8 oracle-written files)");
    let _ = std::fs::remove_dir_all(&directory);
    let _ = std::fs::remove_dir_all(&produced);
}

#[test]
fn independent_reader_and_the_crate_agree_on_rejection() {
    if !python_available() {
        println!("oracle rejection: skipped (python3 unavailable)");
        return;
    }

    let directory = scratch("oracle-bad");
    let f32_tensor = |range: &str| format!(r#""dtype":"F32","shape":[2],"data_offsets":{range}"#);
    let marker = r#""train_station.profile":"1""#;
    let manifest = r#""train_station.manifest":"{\"version\":1,\"entries\":{}}""#;

    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "gap",
            archive(
                &format!(
                    r#"{{"a":{{{}}},"b":{{{}}}}}"#,
                    f32_tensor("[0,8]"),
                    f32_tensor("[12,20]")
                ),
                &[0; 20],
            ),
        ),
        (
            "overlap",
            archive(
                &format!(
                    r#"{{"a":{{{}}},"b":{{{}}}}}"#,
                    f32_tensor("[0,8]"),
                    f32_tensor("[4,12]")
                ),
                &[0; 12],
            ),
        ),
        (
            "trailing",
            archive(&format!(r#"{{"a":{{{}}}}}"#, f32_tensor("[0,8]")), &[0; 9]),
        ),
        (
            "repeated name",
            archive(
                &format!(
                    r#"{{"a":{{{}}},"a":{{{}}}}}"#,
                    f32_tensor("[0,8]"),
                    f32_tensor("[8,16]")
                ),
                &[0; 16],
            ),
        ),
        (
            "metadata number",
            archive(r#"{"__metadata__":{"k":1}}"#, &[]),
        ),
        (
            "unknown dtype",
            archive(
                r#"{"a":{"dtype":"F8_E4M3","shape":[8],"data_offsets":[0,8]}}"#,
                &[0; 8],
            ),
        ),
        (
            "marker only",
            archive(&format!(r#"{{"__metadata__":{{{marker}}}}}"#), &[]),
        ),
        (
            "manifest only",
            archive(&format!(r#"{{"__metadata__":{{{manifest}}}}}"#), &[]),
        ),
        (
            "unknown reserved",
            archive(r#"{"__metadata__":{"train_station.x":"1"}}"#, &[]),
        ),
        (
            "requires_grad on an integer",
            archive(
                r#"{"__metadata__":{"train_station.requires_grad":"[\"a\"]"},"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#,
                &[0; 4],
            ),
        ),
        (
            "requires_grad on a missing tensor",
            archive(
                r#"{"__metadata__":{"train_station.requires_grad":"[\"b\"]"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &[0; 4],
            ),
        ),
        ("leading space", archive(r#" {}"#, &[])),
        ("tab after brace", archive("{}\t", &[])),
    ];

    for (label, bytes) in cases {
        let path = directory.join(format!("{}.safetensors", label.replace(' ', "-")));
        std::fs::write(&path, &bytes).unwrap();

        let (accepted, text) = run(&[Path::new("read"), &path]);
        assert!(!accepted, "oracle accepted {label}: {text}");
        let runtime = default_runtime().unwrap();
        let context = LoadContext::new(&runtime);

        let rejected = Archive::open(Cursor::new(bytes), Limits::default())
            .and_then(|mut archive| archive.load_all(&context))
            .is_err();

        assert!(rejected, "crate accepted {label}");
    }

    let _ = std::fs::remove_dir_all(&directory);
}

fn upstream(arguments: &[&Path]) -> JsonValue {
    let output = run_script("safetensors_oracle.py", arguments);

    assert!(
        output.status.success(),
        "upstream oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let described = JsonValue::read(output.stdout.as_slice(), Limits::default()).unwrap();
    assert_eq!(described["version"].as_str(), Some("0.8.0"));
    described
}

fn upstream_available() -> bool {
    if !python_available() {
        println!("upstream safetensors: skipped (interpreter unavailable)");
        return false;
    }

    let output = run_script("safetensors_oracle.py", &[Path::new("probe")]);
    if output.status.code() == Some(77) && !required() {
        println!("upstream safetensors: skipped (package unavailable)");
        return false;
    }
    assert!(
        output.status.success(),
        "required safetensors 0.8.0 oracle unavailable: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let described = JsonValue::read(output.stdout.as_slice(), Limits::default()).unwrap();
    assert_eq!(described["version"].as_str(), Some("0.8.0"));

    true
}

fn portable_value(row: Row, scalars: bool) -> (Vec<usize>, Vec<u8>) {
    let (_, dtype, shape, text) = row;
    let mut wire = hex(text);
    if !scalars {
        return (shape.to_vec(), wire);
    }
    if wire.is_empty() {
        return (vec![2, 0, 3], wire);
    }

    wire.truncate(width(dtype));
    (Vec::new(), wire)
}

fn check_upstream_entries(described: &JsonValue, scalars: bool) {
    let entries = &described["entries"];
    assert_eq!(entries.as_object().unwrap().len(), PORTABLE.len());

    for &row @ (name, dtype, _, _) in PORTABLE {
        let (shape, wire) = portable_value(row, scalars);
        let entry = &entries[name];
        assert_eq!(
            entry["dtype"].as_str(),
            Some(dtype.to_ascii_uppercase().as_str()),
            "{name}"
        );

        let actual_shape: Vec<_> = entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(actual_shape, shape, "{name}");
        assert_eq!(
            entry["wire_hex"].as_str(),
            Some(to_hex(&wire).as_str()),
            "{name}"
        );
    }
}

#[test]
fn upstream_safetensors_exchanges_every_portable_dtype_in_both_directions() {
    if !upstream_available() {
        return;
    }

    let directory = scratch("upstream-oracle");
    let options = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);

    for (label, scalars) in [("vectors", false), ("scalars", true)] {
        let tensors: Vec<_> = PORTABLE
            .iter()
            .map(|&row @ (name, dtype, _, _)| {
                let (shape, wire) = portable_value(row, scalars);
                (name, from_wire(dtype, &shape, &wire))
            })
            .collect();

        let path = directory.join(format!("crate-{label}.safetensors"));
        save_archive(&path, &borrowed(&tensors), &options).unwrap();
        check_upstream_entries(&upstream(&[Path::new("read"), &path]), scalars);
    }

    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/binary/v1");
    check_upstream_entries(
        &upstream(&[
            Path::new("read"),
            &fixtures.join("portable-all.safetensors"),
        ]),
        false,
    );

    // Upstream accepts the profile-independent requires_grad field as ordinary string metadata.
    let flagged = upstream(&[
        Path::new("read"),
        &fixtures
            .with_file_name("v1-requires-grad")
            .join("portable-requires-grad.safetensors"),
    ]);
    assert_eq!(flagged["entries"].as_object().unwrap().len(), 3);

    let trainable: Vec<_> = PORTABLE
        .iter()
        .map(|&row @ (name, dtype, _, _)| {
            let (shape, wire) = portable_value(row, false);
            let tensor = from_wire(dtype, &shape, &wire);
            match dtype {
                "f32" | "bf16" => (name, tensor.requires_grad(true).unwrap()),
                _ => (name, tensor),
            }
        })
        .collect();
    let path = directory.join("crate-requires-grad.safetensors");
    save_archive(&path, &borrowed(&trainable), &options).unwrap();
    check_upstream_entries(&upstream(&[Path::new("read"), &path]), false);

    let empty = upstream(&[
        Path::new("read"),
        &fixtures.join("empty-archive.safetensors"),
    ]);
    assert!(empty["entries"].as_object().unwrap().is_empty());

    // Upstream writes its own fixed values, never a reserialization of our files.
    let written = upstream(&[Path::new("write"), &directory]);
    assert_eq!(written["files"].as_u64(), Some(2));

    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    for (label, scalars) in [("vectors", false), ("scalars", true)] {
        let path = directory.join(format!("{label}.safetensors"));
        let mut archive = Archive::open_file(&path, Limits::default()).unwrap();
        assert_eq!(archive.metadata().profile(), ArchiveProfile::Portable);
        let loaded = archive.load_all(&context).unwrap();
        assert_eq!(loaded.len(), PORTABLE.len());

        for &row @ (name, dtype, _, _) in PORTABLE {
            let (shape, wire) = portable_value(row, scalars);
            let (_, tensor) = loaded.iter().find(|entry| entry.0 == name).unwrap();
            assert_eq!(tensor.dtype().name(), dtype, "{label}/{name}");
            assert_eq!(tensor.shape(), shape, "{label}/{name}");
            assert_eq!(wire_of(tensor), wire, "{label}/{name}");
        }
    }

    // A shared framing violation must be rejected by the actual upstream parser.
    let path = directory.join("trailing.safetensors");
    std::fs::write(&path, archive("{}", &[0])).unwrap();
    let output = run_script("safetensors_oracle.py", &[Path::new("read"), &path]);
    assert!(
        !output.status.success(),
        "upstream accepted an unindexed payload byte"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("SafetensorError"));

    println!(
        "safetensors 0.8.0: ran; 3 crate-written and 2 upstream-written files, all 14 portable dtypes per file; 3 permanent fixtures; 1 malformed control"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn required_oracle_rejects_missing_interpreter() {
    let directory = scratch("missing-oracle");

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "upstream_safetensors_exchanges_every_portable_dtype_in_both_directions",
            "--nocapture",
        ])
        .env("TS_REQUIRE_SAFETENSORS_ORACLE", "1")
        .env("TS_SAFETENSORS_PYTHON", directory.join("missing-python"))
        .output()
        .unwrap();

    assert!(!output.status.success(), "required oracle silently skipped");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("required safetensors oracle interpreter unavailable")
    );

    std::fs::remove_dir_all(directory).unwrap();
}
