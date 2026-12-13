#![cfg(feature = "io")]

//! Custom codec hex encoding, descriptor resolution and metadata round trips.
mod json_support;

use std::sync::OnceLock;

use train_station::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
use train_station::io::{
    Codec, CodecIdentity, CodecRegistry, F32Codec, IoError, IoErrorKind, JsonOptions, Limits,
    LimitsSpec, LoadContext, WriteOptions,
};
use train_station::memory::MemoryPolicy;
use train_station::{BuiltinCpuProvider, Dtype, Element, Runtime, Tensor, default_runtime};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Padded {
    tag: u8,
    value: u32,
}
// SAFETY: repr(C) Copy value; the descriptor includes Rust's internal padding and its valid
// zero initializes every field.
unsafe impl Element for Padded {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "test-padded",
                    version: "1",
                },
                width: 8,
                alignment: 4,
                element_stride: 8,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: false,
                    complex: false,
                    integer: false,
                    boolean: false,
                },
                zero: &[0; 8],
            })
            .unwrap()
        })
    }
}

struct PaddedCodec;
impl Codec for PaddedCodec {
    type Element = Padded;
    const ID: CodecIdentity = CodecIdentity {
        name: "fields-padded",
        version: "1",
        wire_width: 5,
    };
    fn encode(value: Padded, bytes: &mut [u8]) -> Result<(), IoError> {
        if value.tag == 255 {
            return Err(IoError::new(IoErrorKind::MalformedData, "unencodable tag"));
        }
        bytes[0] = value.tag;
        bytes[1..].copy_from_slice(&value.value.to_le_bytes());
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Padded, IoError> {
        Ok(Padded {
            tag: bytes[0],
            value: u32::from_le_bytes(bytes[1..].try_into().unwrap()),
        })
    }
}

fn runtime() -> Runtime {
    let mut builder = Runtime::builder().memory_policy(MemoryPolicy::bounded(1 << 16, 0).unwrap());
    builder.register_dtype(*Padded::descriptor()).unwrap();

    builder
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn tensor(runtime: &Runtime, tags: &[u8]) -> Tensor {
    let mut builder =
        train_station::TensorBuilder::<Padded>::try_new(runtime, &[tags.len()]).unwrap();

    let values: Vec<_> = tags
        .iter()
        .map(|&tag| Padded {
            tag,
            value: 0x1234_5678 + u32::from(tag),
        })
        .collect();

    builder.extend(&values).unwrap();
    builder.finish().unwrap()
}

fn registry() -> CodecRegistry {
    let mut registry = CodecRegistry::new();
    registry.register::<PaddedCodec>().unwrap();

    registry
}

#[test]
fn custom_codec_uses_explicit_hex_and_resolves_only_registered_identities() {
    let runtime = runtime();
    let registry = registry();
    let source = tensor(&runtime, &[1, 2]);
    let options = JsonOptions::new(&registry);
    let text = source.to_json_with(&options).unwrap();

    let document = json_support::parse(&text);
    assert_eq!(
        document["dtype"],
        json_support::parse(r#"{"name":"test-padded","version":"1"}"#)
    );
    assert_eq!(document["encoding"].as_str(), Some("hex"));
    assert_eq!(
        document["codec"],
        json_support::parse(r#"{"name":"fields-padded","version":"1","wire_width":5}"#)
    );
    assert_eq!(
        document["data"],
        json_support::parse(r#"["0179563412","027a563412"]"#)
    );

    let context = LoadContext::new(&runtime).with_registry(&registry);
    let loaded = Tensor::from_json(&text, &context).unwrap();
    assert_eq!(
        loaded.to_vec::<Padded>().unwrap(),
        source.to_vec::<Padded>().unwrap()
    );

    let fixture = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1/custom-hex.json"),
    )
    .unwrap();
    let fixed = Tensor::from_json(&fixture, &context)
        .unwrap()
        .to_vec::<Padded>()
        .unwrap();

    assert_eq!(
        fixed,
        [
            Padded {
                tag: 1,
                value: 0x1234_5678
            },
            Padded {
                tag: 2,
                value: 0x89ab_cdef
            }
        ]
    );

    // Default builtin registries do not know the dtype in either direction.
    assert_eq!(
        source.to_json().err().unwrap().kind(),
        IoErrorKind::UnsupportedCodec
    );

    let builtin = LoadContext::new(&runtime);
    assert_eq!(
        Tensor::from_json(&text, &builtin).err().unwrap().kind(),
        IoErrorKind::UnsupportedCodec
    );

    let broken = |from: &str, to: &str| text.replacen(from, to, 1);
    let kinds = [
        (
            broken("\"version\":\"1\"", "\"version\":\"2\""),
            IoErrorKind::UnsupportedVersion,
        ),
        (
            broken("fields-padded", "other"),
            IoErrorKind::UnsupportedCodec,
        ),
        (
            broken("\"wire_width\":5", "\"wire_width\":6"),
            IoErrorKind::UnsupportedCodec,
        ),
        (broken("\"hex\"", "\"values\""), IoErrorKind::MalformedData),
        (
            broken("0179563412", "0179563412ff"),
            IoErrorKind::MalformedData,
        ),
        (broken("0179563412", "01795634"), IoErrorKind::MalformedData),
        (
            broken("0179563412", "0179563G12"),
            IoErrorKind::MalformedData,
        ),
        (
            broken("027a563412", "027A563412"),
            IoErrorKind::MalformedData,
        ),
        (broken("027a563412", "\"x\""), IoErrorKind::MalformedData),
        (
            broken("\"codec\":{", "\"unknown\":1,\"codec\":{"),
            IoErrorKind::MalformedData,
        ),
        (
            broken("\"wire_width\":5}", "\"wire_width\":5,\"wire_width\":5}"),
            IoErrorKind::MalformedData,
        ),
        (
            broken("\"wire_width\":5", "\"wire_width\":-5"),
            IoErrorKind::MalformedData,
        ),
    ];

    for (document, kind) in kinds {
        assert_eq!(
            Tensor::from_json(&document, &context).err().unwrap().kind(),
            kind,
            "{document}"
        );
    }

    let without_codec = broken(
        ",\"codec\":{\"name\":\"fields-padded\",\"version\":\"1\",\"wire_width\":5}",
        "",
    );
    assert_eq!(
        Tensor::from_json(&without_codec, &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );

    let builtin_as_object = text.replace("{\"name\":\"test-padded\"", "{\"name\":\"f32\"");
    assert_eq!(
        Tensor::from_json(&builtin_as_object, &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );

    // A failing codec after the header is an error and a generic writer may hold a prefix.
    let failing = tensor(&runtime, &[1, 255]);
    let mut prefix = Vec::new();
    assert_eq!(
        failing
            .write_json(&mut prefix, &options)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );
    assert!(failing.to_json_with(&options).is_err());

    // Name limits apply to the custom descriptor before any byte is written.
    let tight = WriteOptions::new(
        Limits::try_new(LimitsSpec {
            name_bytes: 4,
            ..LimitsSpec::default()
        })
        .unwrap(),
    );

    let mut empty = Vec::new();
    let error = source
        .write_json(&mut empty, &options.clone().with_write_options(tight))
        .err()
        .unwrap();
    assert_eq!((error.kind(), empty.len()), (IoErrorKind::Limit, 0));
}

#[test]
fn a_registry_binding_another_codec_to_a_builtin_dtype_is_rejected() {
    struct Shifted;
    impl Codec for Shifted {
        type Element = f32;
        const ID: CodecIdentity = CodecIdentity {
            name: "shifted-f32",
            version: "1",
            wire_width: 4,
        };
        fn encode(value: f32, bytes: &mut [u8]) -> Result<(), IoError> {
            bytes.copy_from_slice(&(value.to_bits() ^ 1).to_le_bytes());
            Ok(())
        }

        fn decode(bytes: &[u8]) -> Result<f32, IoError> {
            Ok(f32::from_bits(
                u32::from_le_bytes(bytes.try_into().unwrap()) ^ 1,
            ))
        }
    }

    let runtime = default_runtime().unwrap();
    let mut other = CodecRegistry::new();
    other.register::<Shifted>().unwrap();
    let source = Tensor::from_slice(&[1.0f32]).unwrap();
    let options = JsonOptions::new(&other);

    assert_eq!(
        source.to_json_with(&options).err().unwrap().kind(),
        IoErrorKind::UnsupportedCodec
    );

    let context = LoadContext::new(&runtime).with_registry(&other);
    assert_eq!(
        Tensor::from_json(&source.to_json().unwrap(), &context)
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::UnsupportedCodec
    );

    // A registry that explicitly binds the real builtin codec works.
    let mut explicit = CodecRegistry::new();
    explicit.register::<F32Codec>().unwrap();
    let context = LoadContext::new(&runtime).with_registry(&explicit);
    let text = source.to_json_with(&JsonOptions::new(&explicit)).unwrap();
    assert_eq!(
        Tensor::from_json(&text, &context)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0]
    );
}
