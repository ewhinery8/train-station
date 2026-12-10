//! Frozen serde-era bytes, public loader failures and archive digests for Z1–Z5.
use std::fs;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use train_station::io::{
    Archive, CodecRegistry, IoErrorKind, JsonFormat, JsonNumber, JsonObject, JsonOptions,
    JsonValue, Limits, LimitsSpec, LoadContext, MetadataFields, Sha256, TensorIo,
};
use train_station::{Tensor, default_runtime};

use crate::binary_support::{hex, padded_registry, padded_runtime, to_hex};
use crate::json_support::{encode, parse};

fn directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/serde-golden")
}

fn files(directory: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    paths
}

fn assert_bytes(expected: &[u8], actual: &[u8], label: &str) {
    assert_eq!(expected, actual, "golden bytes changed: {label}");
}

fn observe_bytes(path: &Path, actual: &[u8], writing: bool) {
    if writing {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, actual).unwrap();
    } else {
        assert_bytes(
            &fs::read(path).unwrap(),
            actual,
            &path.display().to_string(),
        );
    }
}

fn document_bytes(writing: bool) {
    let root = directory();
    let fixture_directory = root.parent().unwrap().join("v1");
    let paths = files(&fixture_directory);
    assert_eq!(paths.len(), 24, "every committed v1 fixture is covered");

    let runtime = padded_runtime();
    let custom_registry = padded_registry();
    for path in paths {
        let name = path.file_stem().unwrap().to_str().unwrap();

        let registry = if name == "custom-hex" {
            &custom_registry
        } else {
            CodecRegistry::builtins()
        };
        let context = LoadContext::new(&runtime).with_registry(registry);
        let input = fs::read(&path).unwrap();
        let value = parse(&input);
        let (tensor, metadata) =
            Tensor::read_json_with_metadata(Cursor::new(&input), &context).unwrap();

        for (suffix, format) in [
            ("compact", JsonFormat::Compact),
            ("pretty", JsonFormat::Pretty),
        ] {
            let bytes = encode(&value, format);
            observe_bytes(
                &root.join(format!("values/{name}.{suffix}.json")),
                &bytes,
                writing,
            );

            let options = JsonOptions::new(registry)
                .with_format(format)
                .with_metadata(metadata.clone(), MetadataFields::ALL);
            let bytes = tensor.to_json_with(&options).unwrap().into_bytes();
            observe_bytes(
                &root.join(format!("tensors/{name}.{suffix}.json")),
                &bytes,
                writing,
            );
        }
    }

    let input = fs::read(root.join("generated.input.json")).unwrap();
    let value = parse(&input);
    observe_bytes(
        &root.join("generated.compact.json"),
        &encode(&value, JsonFormat::Compact),
        writing,
    );
    observe_bytes(
        &root.join("generated.pretty.json"),
        &encode(&value, JsonFormat::Pretty),
        writing,
    );

    // Exercise the bounded application reader and public writer as well as the document writer.
    let input = format!(
        r#"{{"format":"train-station.tensor","version":1,"dtype":"i8","shape":[1],"encoding":"values","metadata":{{"application":{}}},"data":[1]}}"#,
        String::from_utf8(input).unwrap()
    );
    let registry = CodecRegistry::builtins();
    let context = LoadContext::new(&runtime).with_registry(registry);
    let (tensor, metadata) = Tensor::read_json_with_metadata(Cursor::new(input), &context).unwrap();

    for (suffix, format) in [
        ("compact", JsonFormat::Compact),
        ("pretty", JsonFormat::Pretty),
    ] {
        let options = JsonOptions::new(registry)
            .with_format(format)
            .with_metadata(metadata.clone(), MetadataFields::ALL);
        observe_bytes(
            &root.join(format!("generated.tensor.{suffix}.json")),
            tensor.to_json_with(&options).unwrap().as_bytes(),
            writing,
        );
    }
}

// IoError has no offset accessor. Preserve the location that Display actually reports;
// typed/limit failures deliberately have None instead of an invented reader position.
fn reported_offset(input: &[u8], message: &str) -> Option<usize> {
    let (_, location) = message.rsplit_once(" at line ")?;
    let (line, column) = location.split_once(" column ")?;
    let line: usize = line.parse().ok()?;
    let column: usize = column.parse().ok()?;

    let start = if line == 1 {
        0
    } else {
        input
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte == b'\n')
            .nth(line.checked_sub(2)?)?
            .0
            + 1
    };

    // Store a byte count from the start (serde's one-based byte column), including EOF.
    Some(start + column)
}

fn failures(writing: bool) {
    let root = directory();
    let mut cases = parse(fs::read(root.join("errors.json")).unwrap());
    assert_eq!(cases.as_array().unwrap().len(), 752);
    let runtime = padded_runtime();
    let custom_registry = padded_registry();
    let mut mismatches = Vec::new();

    for case in cases.as_array_mut().unwrap() {
        let input = if let Some(text) = case["input"].as_str() {
            text.as_bytes().to_vec()
        } else {
            hex(case["hex"].as_str().unwrap())
        };

        let mut spec = LimitsSpec::default();
        for (name, value) in case["limits"].as_object().unwrap() {
            let value = usize::try_from(value.as_u64().unwrap()).unwrap();
            match name.as_str() {
                "depth" => spec.depth = value,
                "metadata_bytes" => spec.metadata_bytes = value,
                "encoded_bytes" => spec.encoded_bytes = value,
                "name_bytes" => spec.name_bytes = value,
                "rank" => spec.rank = value,
                "tensor_bytes" => spec.tensor_bytes = value,
                "selected_bytes" => spec.selected_bytes = value,
                "entries" => spec.entries = value,
                "chunk_bytes" => spec.chunk_bytes = value,
                other => panic!("unknown golden limit {other}"),
            }
        }

        let registry = if case["custom"].as_bool().unwrap() {
            &custom_registry
        } else {
            CodecRegistry::builtins()
        };

        let context = LoadContext::new(&runtime)
            .with_registry(registry)
            .with_limits(Limits::try_new(spec).unwrap());
        let limits = context.limits();

        let error = if case["binary"].as_bool().unwrap() {
            Archive::open(Cursor::new(&input), limits)
                .and_then(|mut archive| archive.load_all(&context))
                .err()
        } else {
            Tensor::from_json_bytes(&input, &context).err()
        }
        .unwrap_or_else(|| panic!("accepted malformed golden {:?}", case["label"]));

        let kind = JsonValue::String(format!("{:?}", error.kind()));
        let message = error.to_string();
        let offset = if message.starts_with("invalid safetensors header:") {
            reported_offset(&input[8..], &message).map(|offset| offset + 8)
        } else {
            reported_offset(&input, &message)
        }
        .map_or(JsonValue::Null, JsonValue::from);

        if writing {
            case["kind"] = kind;
            case["offset"] = offset;
        } else if case["kind"] != kind || case["offset"] != offset {
            mismatches.push(format!(
                "{:?}: expected {:?} at {:?}, got {kind:?} at {offset:?}: {error}",
                case["label"], case["kind"], case["offset"]
            ));
        }
    }

    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    if writing {
        fs::write(root.join("errors.json"), encode(&cases, JsonFormat::Pretty)).unwrap();
    }
}

fn digests(writing: bool) {
    let root = directory();
    let fixture_directory = root.parent().unwrap().join("binary/v1");
    let mut records = String::new();

    for path in files(&fixture_directory) {
        let bytes = fs::read(&path).unwrap();
        let name = path.file_name().unwrap().to_str().unwrap();
        records.push_str(&format!(
            "{}  binary/v1/{name}\n",
            to_hex(&Sha256::digest(&bytes))
        ));
    }

    let bytes = fs::read(root.join("support-ledger.019af6ee.json")).unwrap();
    records.push_str(&format!(
        "{}  support-ledger.019af6ee.json\n",
        to_hex(&Sha256::digest(&bytes))
    ));

    observe_bytes(&root.join("sha256.txt"), records.as_bytes(), writing);
}

#[test]
fn golden_json_and_digests_match() {
    document_bytes(false);
    failures(false);
    digests(false);
}

#[test]
fn golden_comparison_rejects_one_flipped_byte() {
    let expected = fs::read(directory().join("generated.compact.json")).unwrap();
    let mut corrupted = expected.clone();
    corrupted[0] ^= 1;

    assert!(
        std::panic::catch_unwind(|| assert_bytes(&expected, &corrupted, "injected byte")).is_err()
    );
}

#[test]
fn owned_document_reader_and_writer_match_every_serde_value_golden() {
    let root = directory();
    let mut cases: Vec<_> = files(&root.parent().unwrap().join("v1"))
        .into_iter()
        .map(|path| {
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            (path, format!("values/{name}"))
        })
        .collect();
    cases.push((root.join("generated.input.json"), "generated".into()));

    for (path, name) in cases {
        let input = fs::read(&path).unwrap();
        let document = JsonValue::read(input.as_slice(), Limits::default()).unwrap();

        for (suffix, format) in [
            ("compact", JsonFormat::Compact),
            ("pretty", JsonFormat::Pretty),
        ] {
            let mut bytes = Vec::new();
            document.write(&mut bytes, format).unwrap();

            assert_bytes(
                &fs::read(root.join(format!("{name}.{suffix}.json"))).unwrap(),
                &bytes,
                &name,
            );

            assert_eq!(
                JsonValue::read(bytes.as_slice(), Limits::default()).unwrap(),
                document,
                "{name}.{suffix} round trip",
            );
        }
    }
}

#[test]
fn owned_model_variants_and_number_boundaries_round_trip_through_both_formats() {
    let numbers = [
        "0",
        "-0.0",
        "-9223372036854775808",
        "18446744073709551615",
        "18446744073709551616",
        "1e+400",
        "-1e-10000",
        "1.00000000000000011102230246251565404236316680908203125",
    ];

    let number_values = numbers
        .into_iter()
        .map(|lexeme| JsonValue::Number(lexeme.parse::<JsonNumber>().unwrap()))
        .collect();
    let document = JsonValue::Object(JsonObject::from([
        ("z".into(), JsonValue::Array(number_values)),
        (
            "é/🚂".into(),
            JsonValue::String("\0\u{1f}\"\\\u{8}\u{c}\n\r\t/é🚂".into()),
        ),
        (
            "a".into(),
            JsonValue::Array(vec![
                JsonValue::Null,
                JsonValue::Bool(false),
                JsonValue::Bool(true),
                JsonValue::Array(Vec::new()),
                JsonValue::Object(JsonObject::new()),
            ]),
        ),
    ]));

    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let mut bytes = Vec::new();
        document.write(&mut bytes, format).unwrap();

        assert_eq!(
            JsonValue::read(bytes.as_slice(), Limits::default()).unwrap(),
            document
        );
    }
}

#[test]
fn owned_document_reader_rejects_duplicates_invalid_unicode_and_non_json_grammar() {
    for input in [
        &b"{\"k\":1,\"\\u006b\":2}"[..],
        b"\"\\ud800\"",
        b"\"\\udc00\"",
        b"\"\\ud800\\u0061\"",
        b"\"\xff\"",
        b"\"\xc0\x80\"",
        b"\"\xed\xa0\x80\"",
        b"\"\xe2\x82\"",
        b"01",
        b"-",
        b"1.",
        b"1e",
        b"1e+",
        b"[1,]",
        b"{\"k\":1,}",
        b"null true",
    ] {
        let error = JsonValue::read(input, Limits::default()).unwrap_err();
        assert_eq!(
            error.kind(),
            train_station::io::IoErrorKind::MalformedData,
            "{input:?}"
        );
    }

    let paired = JsonValue::read(&b"\"\\ud83d\\ude82\""[..], Limits::default()).unwrap();
    assert_eq!(paired.as_str(), Some("🚂"));
}

#[test]
#[ignore = "explicit corpus maintenance only; the original serde writer is in Z1 git history"]
fn write_golden() {
    document_bytes(true);
    failures(true);
    digests(true);
}

struct Trickle<T>(T, bool);

impl<T: Read> Read for Trickle<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.1 = !self.1;

        if self.1 {
            return Err(io::ErrorKind::Interrupted.into());
        }

        let limit = buffer.len().min(1);
        self.0.read(&mut buffer[..limit])
    }
}

impl<T: Seek> Seek for Trickle<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

#[test]
fn semantic_error_offsets_survive_single_byte_interrupted_reads() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let cases = parse(include_bytes!("../fixtures/serde-golden/errors.json"));

    for label in [
        "schema-token-29-f32",
        "metadata-03",
        "multiline-unicode-duplicate",
        "wrong-format",
        "unknown-encoding",
        "duplicate-version",
    ] {
        let case = cases
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["label"].as_str() == Some(label))
            .unwrap();

        let text = case["input"].as_str().unwrap();
        let offset = case["offset"].as_u64().unwrap() as usize;
        let prefix = &text[..offset];
        let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
        let column = prefix.rsplit('\n').next().unwrap().len();

        let error = Tensor::read_json(Trickle(Cursor::new(text), false), &context)
            .err()
            .unwrap();

        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{label}");
        assert!(
            error
                .to_string()
                .ends_with(&format!("at line {line} column {column}")),
            "{label}: {error}"
        );
    }
}
