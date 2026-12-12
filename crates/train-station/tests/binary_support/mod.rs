//! Shared fixtures for the binary archive tests: the permanent value table (identical to
//! `VALUES` and `WIDE` in `spec_oracle.py`), tensor construction from canonical wire
//! bytes through the crate's decoder, and a test-side archive assembler that shares nothing
//! with the crate's writer.
#![allow(dead_code)]
pub mod counting;
pub mod recording;
pub mod sample;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use train_station::io::{Archive, CodecRegistry, Limits, LoadContext};
use train_station::{Tensor, default_runtime};

/// (name, logical dtype, shape, canonical little-endian wire bytes as hex)
pub type Row = (&'static str, &'static str, &'static [usize], &'static str);

pub const PORTABLE: &[Row] = &[
    ("bool", "bool", &[3], "010001"),
    ("i8", "i8", &[3], "ff007f"),
    ("u8", "u8", &[3], "0001ff"),
    ("i16", "i16", &[3], "feff00 00ff7f"),
    ("u16", "u16", &[3], "0000 0100 ffff"),
    ("i32", "i32", &[3], "feffffff 00000000 ffffff7f"),
    ("u32", "u32", &[3], "00000000 01000000 ffffffff"),
    (
        "i64",
        "i64",
        &[3],
        "feffffffffffffff 0000000000000000 ffffffffffffff7f",
    ),
    (
        "u64",
        "u64",
        &[3],
        "0000000000000000 0100000000000000 ffffffffffffffff",
    ),
    ("f32", "f32", &[3], "00000080 4523c17f 0000c03f"),
    (
        "f64",
        "f64",
        &[3],
        "0000000000000080 bc9a78563412f8ff 000000000000f83f",
    ),
    ("f16", "f16", &[3], "0080 017e 003c"),
    ("bf16", "bf16", &[3], "0080 c17f 803f"),
    ("c64", "c64", &[2], "0000803f 00000080 0100c07f 00000040"),
    ("scalar", "f32", &[], "0000003f"),
    ("empty", "f32", &[0, 3], ""),
];
pub const WIDE: &[Row] = &[
    (
        "i128",
        "i128",
        &[2],
        "ffffffffffffffffffffffffffffffff 00000000000000000000000010000000",
    ),
    (
        "u128",
        "u128",
        &[2],
        "00000000000000000000000000000000 ffffffffffffffffffffffffffffffff",
    ),
    ("c128", "c128", &[1], "0000000000000080 010000000000f87f"),
    ("wide_empty", "i128", &[0], ""),
];

pub fn hex(text: &str) -> Vec<u8> {
    let digits: Vec<u8> = text.bytes().filter(|byte| *byte != b' ').collect();
    digits
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn width(dtype: &str) -> usize {
    match dtype {
        "bool" | "i8" | "u8" => 1,
        "i16" | "u16" | "f16" | "bf16" => 2,
        "i32" | "u32" | "f32" => 4,
        "i64" | "u64" | "f64" | "c64" => 8,
        "i128" | "u128" | "c128" => 16,
        other => panic!("unknown dtype {other}"),
    }
}

/// A tensor holding exactly these canonical wire bytes (decoded by the crate's codecs).
pub fn from_wire(dtype: &str, shape: &[usize], wire: &[u8]) -> Tensor {
    let runtime = default_runtime().unwrap();
    let registration = CodecRegistry::builtins()
        .resolve(
            (dtype, "1.0.0"),
            (&format!("le-{dtype}"), "1.0.0", width(dtype)),
        )
        .unwrap();
    let context = LoadContext::new(&runtime);
    let mut session = context.session(Limits::default());
    session
        .load((registration, shape), (&mut &wire[..], wire.len()))
        .unwrap()
        .0
}

/// Canonical wire bytes of a built-in tensor through the registered codec.
pub fn wire_of(tensor: &Tensor) -> Vec<u8> {
    let registration = CodecRegistry::builtins()
        .for_dtype(tensor.dtype().identity())
        .unwrap();
    let mut wire = Vec::new();
    registration
        .encode(tensor, (&mut wire, Limits::default()))
        .unwrap();
    wire
}

pub fn table_tensors(rows: &[Row]) -> Vec<(&'static str, Tensor)> {
    rows.iter()
        .map(|&(name, dtype, shape, text)| (name, from_wire(dtype, shape, &hex(text))))
        .collect()
}

pub fn borrowed<'a>(tensors: &'a [(&'static str, Tensor)]) -> Vec<(&'a str, &'a Tensor)> {
    tensors
        .iter()
        .map(|(name, tensor)| (*name, tensor))
        .collect()
}

/// `u64` length, header padded with spaces to eight bytes, then the payload.
pub fn archive(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut text = header.as_bytes().to_vec();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }

    raw(&text, payload)
}

/// Exactly these header bytes, no padding added.
pub fn raw(header: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(payload);
    bytes
}

pub fn fixture(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/binary/v1")
            .join(name),
    )
    .unwrap()
}

/// A permanent `requires_grad` fixture. These live beside `binary/v1/`, whose file set the
/// frozen serde-era golden corpus pins by digest.
pub fn requires_grad_fixture(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/binary/v1-requires-grad")
            .join(name),
    )
    .unwrap()
}

pub fn open(bytes: Vec<u8>) -> Archive<Cursor<Vec<u8>>> {
    Archive::open(Cursor::new(bytes), Limits::default()).unwrap()
}

pub fn kind_of(bytes: Vec<u8>) -> Option<IoErrorKind> {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    Archive::open(Cursor::new(bytes), Limits::default())
        .and_then(|mut archive| archive.load_all(&context))
        .err()
        .map(|error| error.kind())
}

pub fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "train-station-persistence-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

pub fn names(directory: &Path) -> Vec<String> {
    let mut found: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    found.sort();
    found
}

// ---- a custom dtype with padding and an explicit codec (copied in spirit from adversarial.rs)
use std::sync::OnceLock;

use train_station::io::{Codec, CodecIdentity, IoError, IoErrorKind};
use train_station::{
    BuiltinCpuProvider, Dtype, DtypeCaps, DtypeIdentity, DtypeSpec, Element, Runtime, TensorBuilder,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Padded {
    pub tag: u8,
    pub value: u32,
}
// SAFETY: repr(C) Copy value; the descriptor charges Rust's padding; its valid zero encoding
// initializes every field; unique representation.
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

/// Wire form `tag, value (little endian)`; tag 255 is refused in both directions and tag 254
/// panics while encoding.
pub struct PaddedCodec;
impl Codec for PaddedCodec {
    type Element = Padded;
    const ID: CodecIdentity = CodecIdentity {
        name: "fields-padded",
        version: "1",
        wire_width: 5,
    };
    fn encode(value: Padded, bytes: &mut [u8]) -> Result<(), IoError> {
        if value.tag == 255 {
            return Err(IoError::new(IoErrorKind::MalformedData, "late bad tag"));
        }
        assert_ne!(value.tag, 254, "intentional codec unwind");

        bytes[0] = value.tag;
        bytes[1..].copy_from_slice(&value.value.to_le_bytes());
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Padded, IoError> {
        if bytes[0] == 255 {
            return Err(IoError::new(IoErrorKind::MalformedData, "late bad tag"));
        }
        Ok(Padded {
            tag: bytes[0],
            value: u32::from_le_bytes(bytes[1..].try_into().unwrap()),
        })
    }
}

pub fn padded_runtime() -> Runtime {
    let mut builder = Runtime::builder();
    builder.register_dtype(*Padded::descriptor()).unwrap();
    builder
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

pub fn padded_registry() -> CodecRegistry {
    let mut registry = CodecRegistry::new();
    registry.register::<PaddedCodec>().unwrap();
    registry
}

pub fn padded_tensor(runtime: &Runtime, values: &[Padded]) -> Tensor {
    let mut builder = TensorBuilder::<Padded>::try_new(runtime, &[values.len()]).unwrap();
    builder.extend(values).unwrap();
    builder.finish().unwrap()
}
