//! Literal IEEE encodings and exact binary-fraction fixtures; no candidate conversion.

use super::DIFFERENTIABLE;
use crate::fixture::width_of_name;

pub(super) fn values(dtype: &str, count: usize, fractional: f64) -> Vec<u8> {
    (0..count)
        .flat_map(|index| {
            encode(
                dtype,
                (
                    (index % 3) as f64
                        + if DIFFERENTIABLE.contains(&dtype) {
                            fractional
                        } else {
                            0.0
                        },
                    if dtype.starts_with('c') { 0.5 } else { 0.0 },
                ),
            )
        })
        .collect()
}

/// Fixtures use small binary fractions, exactly representable in both half formats.
pub(in crate::correctness) fn encode(dtype: &str, (real, imaginary): (f64, f64)) -> Vec<u8> {
    match dtype {
        "bool" => vec![u8::from(real != 0.0 || imaginary != 0.0)],
        "f32" => (real as f32).to_le_bytes().to_vec(),
        "f64" => real.to_le_bytes().to_vec(),
        "f16" => {
            let bits = (real as f32).to_bits();
            let value = if real == 0.0 {
                (bits >> 16) as u16 & 0x8000
            } else {
                ((bits >> 16) as u16 & 0x8000)
                    | (((((bits >> 23) & 255) - 112) as u16) << 10)
                    | ((bits >> 13) as u16 & 1023)
            };

            value.to_le_bytes().to_vec()
        }
        "bf16" => (((real as f32).to_bits() >> 16) as u16)
            .to_le_bytes()
            .to_vec(),
        "c64" => [
            (real as f32).to_le_bytes(),
            (imaginary as f32).to_le_bytes(),
        ]
        .concat(),
        "c128" => [real.to_le_bytes(), imaginary.to_le_bytes()].concat(),
        _ => (real as i128).to_le_bytes()[..width_of_name(dtype)].to_vec(),
    }
}

pub(in crate::correctness::cases) fn edge_bytes(dtype: &str, count: usize) -> Vec<u8> {
    let words: Vec<Vec<u8>> = match dtype {
        "f16" => [0x8000u16, 1, 0x7c00, 0xfc00, 0x7d55]
            .map(|bits| bits.to_le_bytes().to_vec())
            .into(),
        "bf16" => [0x8000u16, 1, 0x7f80, 0xff80, 0x7fa5]
            .map(|bits| bits.to_le_bytes().to_vec())
            .into(),
        "f32" | "c64" => [0x80000000u32, 1, 0x7f800000, 0xff800000, 0x7fa12345]
            .map(|bits| {
                if dtype == "c64" {
                    [bits.to_le_bytes(), 0x80000000u32.to_le_bytes()].concat()
                } else {
                    bits.to_le_bytes().to_vec()
                }
            })
            .into(),
        "f64" | "c128" => [
            0x8000000000000000u64,
            1,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff123456789abcd,
        ]
        .map(|bits| {
            if dtype == "c128" {
                [bits.to_le_bytes(), 0x8000000000000000u64.to_le_bytes()].concat()
            } else {
                bits.to_le_bytes().to_vec()
            }
        })
        .into(),
        "bool" => vec![vec![0], vec![1]],
        _ => {
            let width = width_of_name(dtype);
            vec![vec![0; width], vec![255; width], {
                let mut bytes = vec![0; width];
                bytes[width - 1] = 128;
                bytes
            }]
        }
    };

    (0..count)
        .flat_map(|index| words[index % words.len()].clone())
        .collect()
}
