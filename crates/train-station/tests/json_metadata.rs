#![cfg(feature = "io")]

//! Metadata selection, round trips, validation by tensor-only loaders and exact budgets.
mod json_support;

use train_station::io::{
    IoErrorKind, JsonFormat, JsonMetadata, JsonNumber, JsonObject, JsonOptions, JsonValue, Limits,
    LimitsSpec, LoadContext, MetadataFields, TensorIo, WriteOptions,
};
use train_station::{Tensor, default_runtime};

fn full() -> JsonMetadata {
    JsonMetadata::new()
        .with_name("weights")
        .with_tags(["a", "b"])
        .with_source_device("cuda:0")
        .with_tracking(true)
        .with_application(JsonValue::Object(JsonObject::from([
            ("epoch".into(), JsonValue::from(3)),
            ("ratio".into(), JsonValue::try_from(0.25).unwrap()),
            (
                "big".into(),
                JsonValue::from(123456789012345678901234567890u128.to_string()),
            ),
            (
                "n".into(),
                JsonValue::Array(vec![
                    JsonValue::Null,
                    JsonValue::Bool(false),
                    JsonValue::Object(JsonObject::from([(
                        "k".into(),
                        JsonValue::Array(Vec::new()),
                    )])),
                ]),
            ),
            (
                "huge".into(),
                JsonValue::Number("1e+300".parse::<JsonNumber>().unwrap()),
            ),
        ])))
}

#[test]
fn metadata_round_trips_selected_fields_and_absent_metadata_is_empty() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let source = Tensor::from_slice(&[1.5f32, -0.0]).unwrap();
    let bits = |tensor: &Tensor| -> Vec<u32> {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };

    for mask in 0u8..16 {
        let fields = MetadataFields {
            name: mask & 1 != 0,
            tags: mask & 2 != 0,
            source: mask & 4 != 0,
            application: mask & 8 != 0,
        };
        for format in [JsonFormat::Compact, JsonFormat::Pretty] {
            let options = JsonOptions::default()
                .with_format(format)
                .with_metadata(full(), fields);
            let text = source.to_json_with(&options).unwrap();
            let document = json_support::parse(&text);
            assert_eq!(document.get("metadata").is_some(), mask != 0, "mask {mask}");

            let (loaded, metadata) =
                Tensor::read_json_with_metadata(std::io::Cursor::new(text.as_bytes()), &context)
                    .unwrap();
            assert_eq!(
                bits(&loaded),
                bits(&source),
                "minimum reload data intact for {mask}"
            );

            let supplied = full();
            assert_eq!(metadata.name(), supplied.name().filter(|_| fields.name));
            assert_eq!(
                metadata.tags(),
                if fields.tags { supplied.tags() } else { &[] }
            );
            assert_eq!(
                metadata.source_device(),
                supplied.source_device().filter(|_| fields.source)
            );
            assert_eq!(
                metadata.tracking(),
                supplied.tracking().filter(|_| fields.source)
            );
            assert_eq!(
                metadata.application(),
                supplied.application().filter(|_| fields.application)
            );
            assert_eq!(
                Tensor::from_json(&text, &context)
                    .map(|loaded| bits(&loaded))
                    .unwrap(),
                bits(&source)
            );
        }
    }

    let (_, empty) =
        Tensor::read_json_with_metadata(std::io::Cursor::new(source.to_json().unwrap()), &context)
            .unwrap();
    assert_eq!(empty, JsonMetadata::new());
    assert_eq!(
        (empty.name(), empty.tags().len(), empty.application()),
        (None, 0, None)
    );

    // The writer keeps application number lexemes and sorts object keys.
    let text = source
        .to_json_with(&JsonOptions::default().with_metadata(full(), MetadataFields::ALL))
        .unwrap();
    assert!(text.contains(r#""application":{"big":"123456789012345678901234567890","epoch":3,"huge":1e+300,"n":[null,false,{"k":[]}],"ratio":0.25}"#), "{text}");

    let fixture = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1/metadata.json"),
    )
    .unwrap();

    let (_, metadata) =
        Tensor::read_json_with_metadata(std::io::Cursor::new(fixture), &context).unwrap();
    assert_eq!(metadata.name(), Some("weights"));
    assert_eq!(metadata.source_device(), Some("cuda:0"));
    assert_eq!(
        metadata.application().unwrap()["id"].as_str(),
        Some("9007199254740993")
    );
    assert!(matches!(metadata.application(), Some(JsonValue::Object(_))));
}

#[test]
fn tensor_only_loaders_still_validate_metadata_and_bound_it() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let head = r#"{"format":"train-station.tensor","version":1,"dtype":"i8","shape":[1],"encoding":"values","data":[1],"metadata":"#;
    let ok = format!("{head}{{\"name\":\"n\"}}}}");
    assert!(Tensor::from_json(&ok, &context).is_ok());

    for metadata in [
        "1",
        "[]",
        "null",
        r#"{"name":1}"#,
        r#"{"tags":[1]}"#,
        r#"{"tags":"a"}"#,
        r#"{"source":[]}"#,
        r#"{"source":{"device":1}}"#,
        r#"{"source":{"tracking":"yes"}}"#,
        r#"{"source":{"other":1}}"#,
        r#"{"unknown":1}"#,
        r#"{"name":"a","name":"b"}"#,
        r#"{"name":"a","name":"b"}"#,
        r#"{"application":{"k":1,"k":2}}"#,
        r#"{"application":{"k":1,"k":2}}"#,
        r#"{"application":[1,}"#,
        r#"{"source":{"device":"a","device":"b"}}"#,
    ] {
        let text = format!("{head}{metadata}}}");
        assert_eq!(
            Tensor::from_json(&text, &context).err().unwrap().kind(),
            IoErrorKind::MalformedData,
            "{metadata}"
        );
    }

    let base = LimitsSpec::default();
    let limited = |spec: LimitsSpec, text: &str| {
        Tensor::from_json(
            text,
            &LoadContext::new(&runtime).with_limits(Limits::try_new(spec).unwrap()),
        )
        .err()
        .map(|error| error.kind())
    };

    let big = format!(
        "{head}{{\"application\":{{\"k\":\"{}\"}}}}}}",
        "x".repeat(200)
    );

    assert_eq!(
        limited(
            LimitsSpec {
                metadata_bytes: 100,
                ..base
            },
            &big
        ),
        Some(IoErrorKind::Limit)
    );
    assert_eq!(limited(base, &big), None);

    let long_name = format!("{head}{{\"name\":\"{}\"}}}}", "n".repeat(50));
    assert_eq!(
        limited(
            LimitsSpec {
                name_bytes: 49,
                ..base
            },
            &long_name
        ),
        Some(IoErrorKind::Limit)
    );

    let deep = format!(
        "{head}{{\"application\":{}{}}}}}",
        "[".repeat(10),
        "]".repeat(10)
    );
    assert_eq!(
        limited(LimitsSpec { depth: 11, ..base }, &deep),
        Some(IoErrorKind::Limit)
    );
    assert_eq!(limited(LimitsSpec { depth: 12, ..base }, &deep), None);

    let wide = format!("{head}{{\"tags\":[{}]}}}}", vec!["\"tttt\""; 100].join(","));
    assert_eq!(
        limited(
            LimitsSpec {
                metadata_bytes: 300,
                ..base
            },
            &wide
        ),
        Some(IoErrorKind::Limit)
    );
}

#[test]
fn writer_and_reader_agree_on_the_exact_metadata_budget_and_depth() {
    let runtime = default_runtime().unwrap();
    let source = Tensor::from_slice(&[1.5f32]).unwrap();
    let writing = |spec: LimitsSpec, metadata: JsonMetadata| {
        let options = JsonOptions::default()
            .with_write_options(WriteOptions::new(Limits::try_new(spec).unwrap()))
            .with_metadata(metadata, MetadataFields::ALL);
        let mut sink = Vec::new();
        let result = source.write_json(&mut sink, &options);
        (
            result.map(|()| String::from_utf8(sink.clone()).unwrap()),
            sink.len(),
        )
    };

    let base = LimitsSpec::default();
    let smallest = (0..4096usize)
        .find(|&bytes| {
            writing(
                LimitsSpec {
                    metadata_bytes: bytes,
                    ..base
                },
                full(),
            )
            .0
            .is_ok()
        })
        .unwrap();

    let (text, _) = writing(
        LimitsSpec {
            metadata_bytes: smallest,
            ..base
        },
        full(),
    );

    let (error, written) = writing(
        LimitsSpec {
            metadata_bytes: smallest - 1,
            ..base
        },
        full(),
    );

    assert_eq!(
        (error.err().unwrap().kind(), written),
        (IoErrorKind::Limit, 0)
    );

    let read = |bytes: usize| {
        let limits = Limits::try_new(LimitsSpec {
            metadata_bytes: bytes,
            ..base
        })
        .unwrap();
        Tensor::from_json(
            text.as_ref().unwrap(),
            &LoadContext::new(&runtime).with_limits(limits),
        )
        .map(|_| ())
    };

    assert!(read(smallest).is_ok());
    assert_eq!(read(smallest - 1).err().unwrap().kind(), IoErrorKind::Limit);

    let deepest = (1..8)
        .find(|&depth| writing(LimitsSpec { depth, ..base }, full()).0.is_ok())
        .unwrap();
    assert_eq!(
        deepest, 6,
        "root, metadata, application, array, object, array"
    );

    let (text, _) = writing(LimitsSpec { depth: 6, ..base }, full());
    let limits = Limits::try_new(LimitsSpec { depth: 5, ..base }).unwrap();
    assert_eq!(
        Tensor::from_json(
            text.as_ref().unwrap(),
            &LoadContext::new(&runtime).with_limits(limits)
        )
        .err()
        .unwrap()
        .kind(),
        IoErrorKind::Limit
    );
}
