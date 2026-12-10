//! Independent byte encodings of masked scenario values, bit patterns and edge cases.

use crate::fixture::width_of_name;

pub(super) fn masked_number(dtype: &str, real: f64, imaginary: f64) -> Vec<u8> {
    match dtype {
        "bool" => vec![u8::from(real != 0.0)],
        "f32" => (real as f32).to_le_bytes().to_vec(),
        "f64" => real.to_le_bytes().to_vec(),
        "f16" => {
            let bits = (real as f32).to_bits();
            let half = if real == 0.0 {
                (bits >> 16) as u16 & 0x8000
            } else {
                ((bits >> 16) as u16 & 0x8000)
                    | (((((bits >> 23) & 255) - 112) as u16) << 10)
                    | ((bits >> 13) as u16 & 1023)
            };
            half.to_le_bytes().to_vec()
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

pub(super) fn masked_edge(dtype: &str, index: usize) -> Vec<u8> {
    let word = match dtype {
        "f16" => [0x8000u64, 1, 0x7c00, 0xfc00, 0x7e55][index % 5],
        "bf16" => [0x8000u64, 1, 0x7f80, 0xff80, 0x7fc5][index % 5],
        "f32" | "c64" => [0x80000000u64, 1, 0x7f800000, 0xff800000, 0x7fc12345][index % 5],
        "f64" | "c128" => [
            0x8000000000000000u64,
            1,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff8123456789abc,
        ][index % 5],
        "bool" => return vec![(index % 2) as u8],
        _ => {
            return vec![u8::from(!index.is_multiple_of(2)) * 255; width_of_name(dtype)];
        }
    };

    let width = width_of_name(dtype);
    if dtype.starts_with('c') {
        [
            word.to_le_bytes()[..width / 2].to_vec(),
            masked_number(if dtype == "c64" { "f32" } else { "f64" }, -0.5, 0.0),
        ]
        .concat()
    } else {
        word.to_le_bytes()[..width].to_vec()
    }
}
