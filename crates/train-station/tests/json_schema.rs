#![cfg(feature = "io")]

//! Version-1 schema rejection: malformed tokens, members, truncation and limits.
use train_station::io::{IoErrorKind, Limits, LimitsSpec, LoadContext, TensorIo};
use train_station::{C64, Runtime, Tensor, default_runtime};

fn fixture(name: &str) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/v1")
        .join(format!("{name}.json"));
    std::fs::read_to_string(path).unwrap()
}

fn kind_of(runtime: &Runtime, text: &str) -> IoErrorKind {
    Tensor::from_json(text, &LoadContext::new(runtime))
        .err()
        .unwrap_or_else(|| panic!("accepted: {text}"))
        .kind()
}

const HEAD: &str = r#"{"format":"train-station.tensor","version":1,"#;
fn doc(dtype: &str, shape: &str, data: &str) -> String {
    format!(r#"{HEAD}"dtype":{dtype},"shape":{shape},"encoding":"values","data":{data}}}"#)
}

#[test]
fn malformed_values_wrong_types_counts_and_ranges_are_rejected_without_a_tensor() {
    let runtime = default_runtime().unwrap();
    let malformed = IoErrorKind::MalformedData;

    for (dtype, data) in [
        ("bool", "[1]"),
        ("bool", "[\"true\"]"),
        ("i8", "[128]"),
        ("i8", "[-129]"),
        ("i8", "[1.0]"),
        ("i8", "[true]"),
        ("u8", "[-1]"),
        ("u8", "[256]"),
        ("u16", "[65536]"),
        ("i32", "[2147483648]"),
        ("u32", "[4294967296]"),
        ("i64", "[5]"),
        ("i64", "[\"+5\"]"),
        ("i64", "[\"05\"]"),
        ("i64", "[\"-0\"]"),
        ("i64", "[\" 5\"]"),
        ("i64", "[\"9223372036854775808\"]"),
        ("u64", "[\"-1\"]"),
        ("u64", "[\"18446744073709551616\"]"),
        ("i128", "[\"\"]"),
        ("u128", "[\"340282366920938463463374607431768211456\"]"),
        ("f32", "[\"1.5\"]"),
        ("f32", "[\"bits:3FC00000\"]"),
        ("f32", "[\"bits:3fc0000\"]"),
        ("f32", "[\"3fc00000\"]"),
        ("f32", "[\"bits:3fc0000g\"]"),
        ("f32", "[\"bits:+fc00000\"]"),
        ("f32", "[true]"),
        ("f32", "[null]"),
        ("f32", "[[1.0]]"),
        ("f16", "[1.0]"),
        ("f16", "[\"bits:3c0\"]"),
        ("bf16", "[\"bits:3f800\"]"),
        ("f64", "[\"bits:3ff00000\"]"),
        ("c64", "[1.0]"),
        ("c64", "[[1.0]]"),
        ("c64", "[[1.0,2.0,3.0]]"),
        ("c64", "[[[1.0],2.0]]"),
        ("c128", "[[1.0,\"x\"]]"),
        ("f32", "[1,]"),
        ("f32", "[NaN]"),
        ("f32", "[Infinity]"),
        ("f32", "[01]"),
        ("f32", "[+1]"),
        ("f32", "[.5]"),
        ("f32", "[1.]"),
    ] {
        let text = doc(&format!("\"{dtype}\""), "[1]", data);
        assert_eq!(kind_of(&runtime, &text), malformed, "{dtype} {data}");
    }

    // Wrong counts, shape forms and dimension ranges.
    for (shape, data) in [
        ("[2]", "[1]"),
        ("[1]", "[1,2]"),
        ("[0]", "[1]"),
        ("[2,2]", "[1,2,3]"),
    ] {
        assert_eq!(
            kind_of(&runtime, &doc("\"i8\"", shape, data)),
            malformed,
            "{shape}"
        );
    }

    for shape in [
        "[-1]",
        "[1.5]",
        "[\"1\"]",
        "[9007199254740992]",
        "[1e2]",
        "1",
        "[[1]]",
    ] {
        assert_eq!(
            kind_of(&runtime, &doc("\"i8\"", shape, "[1]")),
            malformed,
            "{shape}"
        );
    }
}

#[test]
fn schema_members_versions_duplicates_and_trailing_content_are_rejected() {
    let runtime = default_runtime().unwrap();
    let ok = doc("\"i8\"", "[1]", "[1]");
    assert!(Tensor::from_json(&ok, &LoadContext::new(&runtime)).is_ok());
    let malformed = IoErrorKind::MalformedData;
    let swap = |from: &str, to: &str| ok.replacen(from, to, 1);

    for (text, kind) in [
        (
            swap("\"version\":1", "\"version\":2"),
            IoErrorKind::UnsupportedVersion,
        ),
        (
            swap("\"version\":1", "\"version\":0"),
            IoErrorKind::UnsupportedVersion,
        ),
        (swap("\"version\":1", "\"version\":\"1\""), malformed),
        (swap("\"version\":1", "\"version\":1.0"), malformed),
        (swap("train-station.tensor", "other"), malformed),
        (
            swap("\"dtype\":\"i8\"", "\"dtype\":\"i9\""),
            IoErrorKind::UnsupportedCodec,
        ),
        (
            swap("\"dtype\":\"i8\"", "\"dtype\":\"I8\""),
            IoErrorKind::UnsupportedCodec,
        ),
        (swap("\"values\"", "\"hex\""), malformed),
        (swap("\"values\"", "\"other\""), malformed),
        (swap("\"encoding\":\"values\",", ""), malformed),
        (swap("\"format\":\"train-station.tensor\",", ""), malformed),
        (swap("\"shape\":[1],", ""), malformed),
        (swap("\"dtype\":\"i8\",", ""), malformed),
        (swap("\"version\":1,", ""), malformed),
        (swap("\"data\":[1]", "\"data\":[1],\"extra\":1"), malformed),
        (
            swap(
                "\"data\":[1]",
                "\"data\":[1],\"codec\":{\"name\":\"a\",\"version\":\"1\",\"wire_width\":1}",
            ),
            malformed,
        ),
        (
            swap("\"version\":1,", "\"version\":1,\"version\":1,"),
            malformed,
        ),
        (
            swap("\"version\":1,", "\"version\":1,\"value\\u0065rsion\":1,"),
            malformed,
        ),
        (
            swap(
                "\"dtype\":\"i8\"",
                "\"dtype\":\"i8\",\"d\\u0074ype\":\"i8\"",
            ),
            malformed,
        ),
        (swap("\"data\":[1]", "\"data\":[1],\"data\":[1]"), malformed),
        (format!("{ok}{{}}"), malformed),
        (format!("{ok},"), malformed),
        (format!("{ok}0"), malformed),
        (format!("\u{feff}{ok}"), malformed),
        (format!("[{ok}]"), malformed),
        (String::new(), malformed),
        ("{".into(), malformed),
        ("null".into(), malformed),
        (swap("\"data\":[1]", "\"data\":{}"), malformed),
        (swap("\"data\":[1]", "\"data\":\"1\""), malformed),
        (swap("}", ",}"), malformed),
        (swap("\"shape\":[1]", "\"shape\":[1] /*c*/"), malformed),
    ] {
        assert_eq!(kind_of(&runtime, &text), kind, "{text}");
    }

    assert!(Tensor::from_json(&format!("{ok} \n"), &LoadContext::new(&runtime)).is_ok());
    let invalid_utf8 = b"{\"format\":\"\xff\"}";
    let context = LoadContext::new(&runtime);
    assert_eq!(
        Tensor::from_json_bytes(invalid_utf8, &context)
            .err()
            .unwrap()
            .kind(),
        malformed
    );

    // Dimensions whose product overflows are rejected by the checked layout, with no data.
    let huge = doc("\"i8\"", "[9007199254740991,9007199254740991]", "[]");
    assert!(Tensor::from_json(&huge, &context).is_err());

    // Escaped-equivalent names alone are the same name.
    assert!(Tensor::from_json(&fixture("escaped-keys"), &LoadContext::new(&runtime)).is_ok());
}

#[test]
fn every_truncation_and_late_corruption_is_an_error() {
    let runtime = default_runtime().unwrap();
    let complex = Tensor::from_slice(&[C64::new(1.5, 2.5), C64::new(-0.0, f32::NAN)]).unwrap();
    let integers = Tensor::from_slice(&[i64::MIN, 7]).unwrap();
    let live = runtime.memory_stats().requested_live_bytes();

    for source in [
        complex.to_json().unwrap(),
        integers.to_json().unwrap(),
        fixture("metadata"),
    ] {
        for end in 0..source.len() - 1 {
            if !source.is_char_boundary(end) {
                continue;
            }
            let kind = kind_of(&runtime, &source[..end]);
            assert_eq!(kind, IoErrorKind::MalformedData, "prefix {end}");
        }
    }

    // The last element is malformed only after every earlier one was valid.
    let late = doc("\"f32\"", "[3]", "[1.0,2.0,\"bits:zzzzzzzz\"]");
    assert_eq!(kind_of(&runtime, &late), IoErrorKind::MalformedData);
    let late = doc("\"c64\"", "[2]", "[[1,2],[3,\"x\"]]");
    assert_eq!(kind_of(&runtime, &late), IoErrorKind::MalformedData);
    assert_eq!(
        runtime.memory_stats().requested_live_bytes(),
        live,
        "no partial tensor retained"
    );
}

#[test]
fn limits_reject_before_allocation_and_are_distinct_from_malformed_data() {
    let runtime = default_runtime().unwrap();
    let text = doc("\"f32\"", "[4]", "[1.0,2.0,3.0,4.0]");

    let with = |spec: LimitsSpec| {
        let limits = Limits::try_new(spec).unwrap();
        Tensor::from_json(&text, &LoadContext::new(&runtime).with_limits(limits))
    };
    let base = LimitsSpec::default();
    assert!(with(base).is_ok());

    for spec in [
        LimitsSpec {
            encoded_bytes: text.len() - 1,
            ..base
        },
        LimitsSpec { rank: 0, ..base },
        LimitsSpec {
            tensor_bytes: 15,
            ..base
        },
        LimitsSpec {
            selected_bytes: 15,
            ..base
        },
        LimitsSpec { entries: 0, ..base },
        LimitsSpec {
            chunk_bytes: 7,
            ..base
        },
        LimitsSpec { depth: 1, ..base },
        LimitsSpec {
            name_bytes: 2,
            ..base
        },
    ] {
        assert_eq!(
            with(spec).err().unwrap().kind(),
            IoErrorKind::Limit,
            "{spec:?}"
        );
    }

    assert!(
        with(LimitsSpec {
            chunk_bytes: 8,
            tensor_bytes: 16,
            encoded_bytes: text.len(),
            ..base
        })
        .is_ok()
    );

    let wide = doc("\"c64\"", "[1]", "[[1,2]]");
    let shallow = Limits::try_new(LimitsSpec { depth: 2, ..base }).unwrap();
    assert_eq!(
        Tensor::from_json(&wide, &LoadContext::new(&runtime).with_limits(shallow))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
}

mod limits {
    use std::cell::Cell;
    use std::io::{self, Cursor, Read, Seek, SeekFrom};

    use train_station::io::{IoErrorKind, JsonValue, Limits, LimitsSpec, LoadContext, TensorIo};
    use train_station::{Runtime, Tensor, default_runtime};

    struct Counting<'a> {
        input: Cursor<&'a [u8]>,
        bytes: &'a Cell<usize>,
        runtime: &'a Runtime,
        peak_tensor_bytes: &'a Cell<usize>,
    }

    impl Read for Counting<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.peak_tensor_bytes.set(
                self.peak_tensor_bytes
                    .get()
                    .max(self.runtime.memory_stats().requested_live_bytes()),
            );
            let count = buffer.len().min(1);
            let read = self.input.read(&mut buffer[..count])?;
            self.bytes.set(self.bytes.get() + read);
            Ok(read)
        }
    }

    impl Seek for Counting<'_> {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.input.seek(position)
        }
    }

    fn one_below_each_limit(exact: LimitsSpec) -> Vec<(&'static str, LimitsSpec)> {
        let mut cases = Vec::new();

        for field in 0..9 {
            let mut spec = exact;
            let name = match field {
                0 => {
                    spec.encoded_bytes -= 1;
                    "encoded_bytes"
                }
                1 => {
                    spec.rank -= 1;
                    "rank"
                }
                2 => {
                    spec.entries -= 1;
                    "entries"
                }
                3 => {
                    spec.name_bytes -= 1;
                    "name_bytes"
                }
                4 => {
                    spec.metadata_bytes -= 1;
                    "metadata_bytes"
                }
                5 => {
                    spec.tensor_bytes -= 1;
                    "tensor_bytes"
                }
                6 => {
                    spec.selected_bytes -= 1;
                    "selected_bytes"
                }
                7 => {
                    spec.chunk_bytes -= 1;
                    "chunk_bytes"
                }
                _ => {
                    spec.depth -= 1;
                    "depth"
                }
            };
            cases.push((name, spec));
        }

        cases
    }

    #[test]
    fn counting_reader_accepts_exact_limits_and_rejects_one_past_before_tensor_allocation() {
        let runtime = default_runtime().unwrap();
        let text = concat!(
            r#"{"format":"train-station.tensor","version":1,"dtype":"f32","shape":[1],"#,
            r#""encoding":"values","data":[1.0],"metadata":{"name":"xxxxxxxxxxxxxxxxxxxxx"}}"#,
        );

        // Metadata costs eight bytes for its object, four for "name", and 21 for the string.
        let exact = LimitsSpec {
            encoded_bytes: text.len(),
            rank: 1,
            entries: 1,
            name_bytes: 21,
            metadata_bytes: 33,
            tensor_bytes: 4,
            selected_bytes: 4,
            chunk_bytes: 8,
            depth: 2,
        };
        let baseline = runtime.memory_stats().requested_live_bytes();

        for (name, spec) in std::iter::once(("exact", exact)).chain(one_below_each_limit(exact)) {
            let bytes = Cell::new(0);
            let peak_tensor_bytes = Cell::new(baseline);
            let reader = Counting {
                input: Cursor::new(text.as_bytes()),
                bytes: &bytes,
                runtime: &runtime,
                peak_tensor_bytes: &peak_tensor_bytes,
            };
            let context = LoadContext::new(&runtime).with_limits(Limits::try_new(spec).unwrap());
            let result = Tensor::read_json(reader, &context);

            if name == "exact" {
                let loaded = result.unwrap();
                assert_eq!(loaded.to_vec::<f32>().unwrap(), [1.0]);
                assert_eq!(bytes.get(), 2 * text.len(), "two complete bounded passes");
                drop(loaded);
            } else {
                assert_eq!(result.err().unwrap().kind(), IoErrorKind::Limit, "{name}");
                assert_eq!(
                    peak_tensor_bytes.get(),
                    baseline,
                    "{name} allocated a tensor"
                );
                assert!(bytes.get() <= 2 * text.len(), "{name}");
            }

            assert_eq!(
                runtime.memory_stats().requested_live_bytes(),
                baseline,
                "{name}"
            );
        }
    }

    #[test]
    fn counting_reader_stops_oversized_metadata_tokens_without_reading_their_tail() {
        let runtime = default_runtime().unwrap();

        // A string costs its decoded bytes; a number additionally costs one eight-byte node.
        for (token, expected_prefix) in [
            (format!("\"{}\"", "x".repeat(10_000)), 34),
            ("1".repeat(10_000), 26),
        ] {
            let bytes = Cell::new(0);
            let peak_tensor_bytes = Cell::new(0);
            let reader = Counting {
                input: Cursor::new(token.as_bytes()),
                bytes: &bytes,
                runtime: &runtime,
                peak_tensor_bytes: &peak_tensor_bytes,
            };
            let limits = Limits::try_new(LimitsSpec {
                metadata_bytes: 32,
                ..LimitsSpec::default()
            })
            .unwrap();

            let error = JsonValue::read(reader, limits).unwrap_err();
            assert_eq!(error.kind(), IoErrorKind::Limit);
            assert!(bytes.get() <= expected_prefix, "read {} bytes", bytes.get());
        }
    }

    #[test]
    fn counting_reader_bounds_escaped_names_by_decoded_utf8_bytes() {
        let runtime = default_runtime().unwrap();

        for name in [
            r#"\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9"#,
            "ééééééééééé",
        ] {
            let prefix = concat!(
                r#"{"format":"train-station.tensor","version":1,"dtype":"i8","shape":[1],"#,
                r#""encoding":"values","metadata":{"name":""#,
            );

            let text = format!("{prefix}{name}\"}},\"data\":[1]}}");

            for name_bytes in [21, 22] {
                let bytes = Cell::new(0);
                let peak_tensor_bytes = Cell::new(0);
                let reader = Counting {
                    input: Cursor::new(text.as_bytes()),
                    bytes: &bytes,
                    runtime: &runtime,
                    peak_tensor_bytes: &peak_tensor_bytes,
                };

                let context = LoadContext::new(&runtime).with_limits(
                    Limits::try_new(LimitsSpec {
                        name_bytes,
                        ..LimitsSpec::default()
                    })
                    .unwrap(),
                );

                let result = Tensor::read_json(reader, &context);
                if name_bytes == 22 {
                    assert_eq!(result.unwrap().to_vec::<i8>().unwrap(), [1]);
                } else {
                    assert_eq!(result.err().unwrap().kind(), IoErrorKind::Limit);
                    assert!(bytes.get() <= prefix.len() + name.len());
                    assert_eq!(peak_tensor_bytes.get(), 0);
                }
            }
        }
    }
}
