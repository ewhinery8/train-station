//! Safetensors header grammar: upstream dtype codes, a duplicate-rejecting reader and the
//! deterministic writer. Header meaning beyond the grammar belongs to `profile.rs`.
use std::io::Write;

use crate::io::json::Kind;

use super::digest::DIGEST_HEX;

mod decode;
pub(super) use decode::parse;

/// Largest header the upstream format accepts, independent of the caller's policy.
pub(in crate::io) const MAX_HEADER_BYTES: usize = 100_000_000;
/// Bytes of the little-endian header length.
pub(in crate::io) const LENGTH_BYTES: usize = 8;
/// Header member holding the free-form string-to-string map.
pub(in crate::io) const METADATA_KEY: &str = "__metadata__";

/// Dtypes that have a native safetensors code. Their file bytes are the little-endian built-in
/// codec bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum SafetensorsDtype {
    /// Canonical one-byte Boolean.
    Bool,
    /// Unsigned eight-bit integer.
    U8,
    /// Signed eight-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Unsigned 16-bit integer.
    U16,
    /// Signed 32-bit integer.
    I32,
    /// Unsigned 32-bit integer.
    U32,
    /// IEEE binary32 floating point.
    F32,
    /// Complex pair of binary32 components, real then imaginary.
    C64,
    /// IEEE binary64 floating point.
    F64,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 64-bit integer.
    U64,
    /// IEEE binary16 floating point.
    F16,
    /// Bfloat16 floating point.
    Bf16,
}

const ALL: [SafetensorsDtype; 14] = [
    SafetensorsDtype::Bool,
    SafetensorsDtype::U8,
    SafetensorsDtype::I8,
    SafetensorsDtype::I16,
    SafetensorsDtype::U16,
    SafetensorsDtype::I32,
    SafetensorsDtype::U32,
    SafetensorsDtype::F32,
    SafetensorsDtype::C64,
    SafetensorsDtype::F64,
    SafetensorsDtype::I64,
    SafetensorsDtype::U64,
    SafetensorsDtype::F16,
    SafetensorsDtype::Bf16,
];
impl SafetensorsDtype {
    /// The code written in the archive header, spelled as the safetensors specification
    /// spells it, for example `BF16`.
    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::F32 => "F32",
            Self::C64 => "C64",
            Self::F64 => "F64",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
        }
    }

    /// Bytes per element in the file.
    #[inline]
    pub const fn width(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::C64 | Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    pub(in crate::io) fn from_code(code: &str) -> Option<Self> {
        ALL.into_iter().find(|dtype| dtype.code() == code)
    }

    /// The built-in logical dtype whose little-endian codec bytes this code denotes.
    pub(in crate::io) const fn kind(self) -> Kind {
        match self {
            Self::Bool => Kind::Bool,
            Self::U8 => Kind::U8,
            Self::I8 => Kind::I8,
            Self::I16 => Kind::I16,
            Self::U16 => Kind::U16,
            Self::I32 => Kind::I32,
            Self::U32 => Kind::U32,
            Self::F32 => Kind::F32,
            Self::C64 => Kind::C64,
            Self::F64 => Kind::F64,
            Self::I64 => Kind::I64,
            Self::U64 => Kind::U64,
            Self::F16 => Kind::F16,
            Self::Bf16 => Kind::Bf16,
        }
    }

    /// `None` for the dtypes upstream has no code for (`I128`, `U128`, `C128`).
    pub(in crate::io) fn from_kind(kind: Kind) -> Option<Self> {
        ALL.into_iter().find(|dtype| dtype.kind() == kind)
    }
}

/// Bit widths of upstream 0.8.0 codes that have no Train Station logical type.
pub(super) fn unsupported_bits(code: &str) -> Option<usize> {
    match code {
        "F4" => Some(4),
        "F6_E2M3" | "F6_E3M2" => Some(6),
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F8_E4M3FNUZ" | "F8_E5M2FNUZ" => Some(8),
        _ => None,
    }
}

/// One tensor row exactly as written: nothing is interpreted beyond the grammar.
pub(super) struct RawTensor {
    pub(super) name: String,
    pub(super) dtype: String,
    pub(super) shape: Vec<u64>,
    pub(super) range: (u64, u64),
}

#[derive(Default)]
pub(super) struct RawHeader {
    pub(super) metadata: Option<Vec<(String, String)>>,
    pub(super) tensors: Vec<RawTensor>,
}

/// Value of one `__metadata__` member as written.
pub(super) enum FieldValue {
    Text(String),
    /// A JSON object string mapping the listed tensor names to 64-digit hexadecimal digests;
    /// each digest is a fixed-width slot patched after the payload is hashed.
    Digests(Vec<String>),
}

pub(super) struct Field {
    pub(super) key: String,
    pub(super) value: FieldValue,
}

pub(super) struct Row<'a> {
    pub(super) name: &'a str,
    pub(super) code: SafetensorsDtype,
    pub(super) shape: &'a [usize],
    pub(super) range: (usize, usize),
}

/// Padded header bytes and the offset of each digest slot, in `Digests` order.
pub(super) struct Emitted {
    pub(super) bytes: Vec<u8>,
    pub(super) slots: Vec<usize>,
}

fn escape(out: &mut Vec<u8>, text: &str) {
    crate::io::json::format::write_escaped(out, text).expect("writing to a Vec cannot fail");
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.push(b'"');
    escape(out, text);
    out.push(b'"');
}

/// Writes the deterministic header: `__metadata__` first (keys in the order given), then the
/// rows in payload order; padded with spaces to a multiple of eight bytes.
pub(super) fn emit<'a>(fields: &[Field], rows: impl Iterator<Item = Row<'a>>) -> Emitted {
    let mut out = Vec::with_capacity(256);
    let mut slots = Vec::new();
    out.push(b'{');
    let mut separator = false;

    if !fields.is_empty() {
        out.extend_from_slice(b"\"__metadata__\":{");

        for (position, field) in fields.iter().enumerate() {
            if position != 0 {
                out.push(b',');
            }
            string(&mut out, &field.key);
            out.push(b':');
            match &field.value {
                FieldValue::Text(text) => string(&mut out, text),
                FieldValue::Digests(names) => digests(&mut out, &mut slots, names),
            }
        }

        out.push(b'}');
        separator = true;
    }

    for row in rows {
        if separator {
            out.push(b',');
        }
        separator = true;

        string(&mut out, row.name);
        out.extend_from_slice(b":{\"dtype\":\"");
        out.extend_from_slice(row.code.code().as_bytes());
        out.extend_from_slice(b"\",\"shape\":[");

        for (position, dimension) in row.shape.iter().enumerate() {
            if position != 0 {
                out.push(b',');
            }
            write!(out, "{dimension}").expect("writing to a Vec cannot fail");
        }

        write!(
            out,
            "],\"data_offsets\":[{},{}]}}",
            row.range.0, row.range.1
        )
        .expect("writing to a Vec cannot fail");
    }

    out.push(b'}');
    out.resize(out.len().next_multiple_of(LENGTH_BYTES), b' ');
    Emitted { bytes: out, slots }
}

/// The inner object text is itself JSON, so each piece is escaped once for the inner object
/// and once more as part of the outer string; the digest slots hold zeros until patched.
fn digests(out: &mut Vec<u8>, slots: &mut Vec<usize>, names: &[String]) {
    out.push(b'"');
    out.push(b'{');

    for (position, name) in names.iter().enumerate() {
        let mut inner = Vec::new();
        if position != 0 {
            inner.push(b',');
        }
        string(&mut inner, name);
        inner.extend_from_slice(b":\"");

        escape(
            out,
            std::str::from_utf8(&inner).expect("escaped JSON is UTF-8"),
        );

        slots.push(out.len());
        out.resize(out.len() + DIGEST_HEX, b'0');
        escape(out, "\"");
    }

    out.push(b'}');
    out.push(b'"');
}
