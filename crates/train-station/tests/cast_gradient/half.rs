//! Independent IEEE binary16 and bfloat16 oracles written from the field layout and exact
//! value arithmetic: no call to the library's encoder or decoder.
use train_station::{Bf16, F16};

/// Field widths of a half format: fraction bits and exponent bias.
#[derive(Clone, Copy)]
pub struct Format {
    fraction: u32,
    bias: i32,
}

pub const BINARY16: Format = Format {
    fraction: 10,
    bias: 15,
};
pub const BFLOAT16: Format = Format {
    fraction: 7,
    bias: 127,
};

impl Format {
    /// The value of a stored pattern.
    pub fn decode(self, bits: u16) -> f32 {
        let exponent_ones = (1u16 << (15 - self.fraction)) - 1;
        let field = (bits >> self.fraction) & exponent_ones;
        let mantissa = f64::from(bits & ((1 << self.fraction) - 1));
        let negative = bits & 0x8000 != 0;
        let magnitude = if field == exponent_ones {
            if mantissa == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        } else if field == 0 {
            mantissa * 2f64.powi(1 - self.bias - self.fraction as i32)
        } else {
            (f64::from(1u32 << self.fraction) + mantissa)
                * 2f64.powi(i32::from(field) - self.bias - self.fraction as i32)
        };

        (if negative { -magnitude } else { magnitude }) as f32
    }

    /// The pattern of a value the format holds exactly.
    pub fn encode_exact(self, value: f64) -> u16 {
        let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
        if value == 0.0 {
            return sign;
        }

        let exponent = (((value.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023).max(1 - self.bias);
        let quantum = 2f64.powi(exponent - self.fraction as i32);
        let units = value.abs() / quantum;

        assert_eq!(units, units.trunc(), "{value} is not exact in the format");
        let units = units as u32;
        let bits = if exponent == 1 - self.bias && units < (1 << self.fraction) {
            units
        } else {
            (((exponent + self.bias) as u32) << self.fraction) | (units - (1 << self.fraction))
        };

        sign | bits as u16
    }

    /// `value` rounded to the format, to nearest with ties to even, overflowing to infinity.
    pub fn round(self, value: f32) -> f32 {
        self.round_f64(f64::from(value)) as f32
    }

    /// The same rounding of an F64 value (every half value is exact in F64).
    pub fn round_f64(self, value: f64) -> f64 {
        if !value.is_finite() || value == 0.0 {
            return value;
        }

        let magnitude = value.abs();
        let exponent = (((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(1 - self.bias);
        let quantum = 2f64.powi(exponent - self.fraction as i32);
        let scaled = magnitude / quantum;
        let floor = scaled.floor();
        let tie_to_even = scaled - floor == 0.5 && floor % 2.0 == 0.0;
        let units = if scaled - floor > 0.5 || (scaled - floor == 0.5 && !tie_to_even) {
            floor + 1.0
        } else {
            floor
        };
        let rounded = units * quantum;
        let rounded = if rounded >= 2f64.powi(self.bias + 1) {
            f64::INFINITY
        } else {
            rounded
        };

        if value < 0.0 { -rounded } else { rounded }
    }
}

pub fn f16_bits(value: f64) -> F16 {
    F16::from_bits(BINARY16.encode_exact(value))
}

pub fn bf16_bits(value: f64) -> Bf16 {
    Bf16::from_bits(BFLOAT16.encode_exact(value))
}
