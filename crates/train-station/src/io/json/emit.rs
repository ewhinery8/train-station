//! Version-1 element emission from the explicit little-endian codec representation.
use std::io::Write;

use crate::io::IoError;
use crate::io::json::format::Formatter;
use crate::io::json::schema::{Kind, Token};

pub(in crate::io) fn emit<W: Write>(
    token: Token,
    bytes: &[u8],
    output: (&mut Formatter<W>, &mut bool),
) -> Result<(), IoError> {
    let (formatter, populated) = output;
    let width = match token {
        Token::Hex(width) => width,
        Token::Builtin(kind) => kind.codec_identity().wire_width,
    };

    for chunk in bytes.chunks_exact(width) {
        formatter.element(populated)?;
        element(token, chunk, formatter)?;
    }

    Ok(())
}

fn element<W: Write>(
    token: Token,
    bytes: &[u8],
    formatter: &mut Formatter<W>,
) -> Result<(), IoError> {
    macro_rules! little {
        ($type:ty) => {
            <$type>::from_le_bytes(bytes.try_into().expect("whole codec element"))
        };
    }
    macro_rules! decimal_string {
        ($type:ty) => {{
            formatter.raw(b"\"")?;
            formatter.display(little!($type))?;
            formatter.raw(b"\"")
        }};
    }

    let Token::Builtin(kind) = token else {
        formatter.raw(b"\"")?;
        for byte in bytes {
            formatter.display(format_args!("{byte:02x}"))?;
        }
        return formatter.raw(b"\"");
    };
    match kind {
        Kind::Bool => formatter.raw(if bytes[0] == 0 { b"false" } else { b"true" }),
        Kind::I8 => formatter.display(little!(i8)),
        Kind::U8 => formatter.display(bytes[0]),
        Kind::I16 => formatter.display(little!(i16)),
        Kind::U16 => formatter.display(little!(u16)),
        Kind::I32 => formatter.display(little!(i32)),
        Kind::U32 => formatter.display(little!(u32)),
        Kind::I64 => decimal_string!(i64),
        Kind::U64 => decimal_string!(u64),
        Kind::I128 => decimal_string!(i128),
        Kind::U128 => decimal_string!(u128),
        Kind::F32 => real32(little!(f32), formatter),
        Kind::F64 => real64(little!(f64), formatter),
        Kind::F16 | Kind::Bf16 => bits(u128::from(little!(u16)), 2, formatter),
        Kind::C64 => {
            formatter.begin_array()?;
            let mut populated = false;
            for component in bytes.as_chunks::<4>().0 {
                formatter.element(&mut populated)?;
                real32(f32::from_le_bytes(*component), formatter)?;
            }
            formatter.end_array(populated)
        }
        Kind::C128 => {
            formatter.begin_array()?;
            let mut populated = false;
            for component in bytes.as_chunks::<8>().0 {
                formatter.element(&mut populated)?;
                real64(f64::from_le_bytes(*component), formatter)?;
            }
            formatter.end_array(populated)
        }
    }
}

fn bits<W: Write>(
    pattern: u128,
    width: usize,
    formatter: &mut Formatter<W>,
) -> Result<(), IoError> {
    formatter.display(format_args!(
        "\"bits:{pattern:0digits$x}\"",
        digits = width * 2
    ))
}

fn real32<W: Write>(value: f32, formatter: &mut Formatter<W>) -> Result<(), IoError> {
    if value.is_finite() && value.to_bits() != 1 << 31 {
        formatter.float32(value)
    } else {
        bits(u128::from(value.to_bits()), 4, formatter)
    }
}

fn real64<W: Write>(value: f64, formatter: &mut Formatter<W>) -> Result<(), IoError> {
    if value.is_finite() && value.to_bits() != 1 << 63 {
        formatter.float64(value)
    } else {
        bits(u128::from(value.to_bits()), 8, formatter)
    }
}
