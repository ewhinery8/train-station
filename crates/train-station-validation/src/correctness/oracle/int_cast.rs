//! Independent expectations of numeric conversion and promotion.
//!
//! A floating value is decoded from its IEEE bits into an exact significand and exponent, cut at
//! the binary point with limb shifts and compared with the integer limits as exact integers: no
//! floating-point constant and no `as` cast stands in for a range check. An integer converts to
//! a float by exact round-to-nearest-even on its bits.

use crate::correctness::oracle::int_exact::{IntSpec, Wide};

/// Precision and exponent field of an IEEE binary format.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct FloatFormat {
    /// Significand bits including the hidden one.
    pub precision: u32,
    pub exponent_bits: u32,
}

/// Value class of a dtype.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Class {
    Bool,
    Int(IntSpec),
    Float(FloatFormat),
    /// Two floats of one format, the real part first (a source class only: `int_cast_c64`).
    Complex(FloatFormat),
}

/// A built-in dtype as the oracle knows it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Numeric {
    pub name: &'static str,
    pub class: Class,
}

const fn int(name: &'static str, bits: u32, signed: bool) -> Numeric {
    Numeric {
        name,
        class: Class::Int(IntSpec { bits, signed }),
    }
}

/// Every built-in dtype in manifest order: Bool, the ten integers, F32, F64.
pub(crate) const NUMERICS: [Numeric; 13] = [
    Numeric {
        name: "bool",
        class: Class::Bool,
    },
    int("i8", 8, true),
    int("u8", 8, false),
    int("i16", 16, true),
    int("u16", 16, false),
    int("i32", 32, true),
    int("u32", 32, false),
    int("i64", 64, true),
    int("u64", 64, false),
    int("i128", 128, true),
    int("u128", 128, false),
    Numeric {
        name: "f32",
        class: Class::Float(FloatFormat {
            precision: 24,
            exponent_bits: 8,
        }),
    },
    Numeric {
        name: "f64",
        class: Class::Float(FloatFormat {
            precision: 53,
            exponent_bits: 11,
        }),
    },
];

/// The oracle's dtype named `name`.
pub(crate) fn numeric(name: &str) -> &'static Numeric {
    NUMERICS
        .iter()
        .find(|entry| entry.name == name)
        .unwrap_or_else(|| panic!("unknown dtype {name}"))
}

impl Numeric {
    /// Element width in bytes.
    pub(crate) fn width(&self) -> usize {
        match self.class {
            Class::Bool => 1,
            Class::Int(spec) => spec.bits as usize / 8,
            Class::Float(format) => (format.precision + format.exponent_bits) as usize / 8,
            Class::Complex(format) => 2 * ((format.precision + format.exponent_bits) as usize / 8),
        }
    }

    /// The integer spec of an integer or Bool dtype (Bool is one value bit, stored in a byte).
    pub(crate) fn int_spec(&self) -> Option<IntSpec> {
        match self.class {
            Class::Bool => Some(IntSpec {
                bits: 8,
                signed: false,
            }),
            Class::Int(spec) => Some(spec),
            Class::Float(_) | Class::Complex(_) => None,
        }
    }
}

/// How a conversion treats a value the target cannot hold.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Mode {
    Exact,
    Truncate,
    Saturate,
}

impl Mode {
    pub(crate) const ALL: [Self; 3] = [Self::Exact, Self::Truncate, Self::Saturate];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Truncate => "truncate",
            Self::Saturate => "saturate",
        }
    }

    /// The mode word of the cast attribute (and of the reference recipe).
    pub(crate) fn word(self) -> u32 {
        match self {
            Self::Exact => 0,
            Self::Truncate => 1,
            Self::Saturate => 2,
        }
    }
}

/// A decoded floating-point value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Decoded {
    Nan,
    Infinite {
        negative: bool,
    },
    /// `(-1)^negative * significand * 2^exponent`.
    Finite {
        negative: bool,
        significand: u64,
        exponent: i32,
    },
}

fn decode(format: FloatFormat, bytes: &[u8]) -> Decoded {
    let mut bits = 0u64;

    for (index, byte) in bytes.iter().enumerate() {
        bits |= u64::from(*byte) << (index * 8);
    }

    let fraction_bits = format.precision - 1;
    let negative = (bits >> (fraction_bits + format.exponent_bits)) & 1 == 1;
    let field = (bits >> fraction_bits) & ((1u64 << format.exponent_bits) - 1);
    let fraction = bits & ((1u64 << fraction_bits) - 1);
    let bias = (1i32 << (format.exponent_bits - 1)) - 1;

    if field == (1u64 << format.exponent_bits) - 1 {
        return if fraction == 0 {
            Decoded::Infinite { negative }
        } else {
            Decoded::Nan
        };
    }
    if field == 0 {
        return Decoded::Finite {
            negative,
            significand: fraction,
            exponent: 1 - bias - fraction_bits as i32,
        };
    }

    Decoded::Finite {
        negative,
        significand: fraction | (1u64 << fraction_bits),
        exponent: field as i32 - bias - fraction_bits as i32,
    }
}

/// The integer part of a finite float and whether a fraction was cut off; `None` when the
/// magnitude exceeds 2^200 (far outside every dtype, and outside `Wide`'s comfortable range).
fn integral_part(negative: bool, significand: u64, exponent: i32) -> Option<(Wide, bool)> {
    let base = Wide::from_u128(u128::from(significand));

    let (integer, fraction) = if exponent >= 0 {
        if base.bit_length() + exponent as u32 > 200 {
            return None;
        }
        (base.shifted_left(exponent as u32), false)
    } else {
        let shift = exponent.unsigned_abs().min(100);
        (base.shifted_right(shift), base.has_low_bits(shift))
    };

    Some((if negative { integer.negated() } else { integer }, fraction))
}

/// Why a mode rejects a value. The magnitude is the exact integral part (the far side of every
/// dtype limit is far below 2^200, where a float too large for `Wide` is reported).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Rejection {
    NotANumber,
    Infinite {
        negative: bool,
    },
    /// A float with a fraction where the mode needs an integer.
    Fraction,
    /// Above the dtype's greatest value.
    TooHigh(Wide),
    /// Below the dtype's least value.
    TooLow(Wide),
    /// Neither 0 nor 1 where Exact converts to Bool.
    NotBoolean,
}

/// The conversion result for one element, or the reason the mode rejects the value.
pub(crate) fn verdict(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    element: &[u8],
) -> Result<Vec<u8>, Rejection> {
    match (from.class, to.class) {
        (Class::Float(_), Class::Float(_)) => {
            panic!("float to float casts are the F32/F64 operations")
        }
        (Class::Complex(_), Class::Float(_) | Class::Complex(_)) => {
            panic!("complex to float and complex casts are the float and complex tables")
        }
        (_, Class::Complex(_)) => panic!("a complex dtype is a source class only"),
        (Class::Complex(part), Class::Bool) => complex_to_bool(part, element, mode),
        (Class::Complex(part), Class::Int(spec)) => {
            // Every integer target reads the real part and never examines the imaginary one.
            let width = element.len() / 2;
            float_to_int(decode(part, &element[..width]), spec, mode)
        }
        (Class::Float(source), Class::Bool) => float_to_bool(decode(source, element), mode),
        (Class::Float(source), Class::Int(spec)) => {
            float_to_int(decode(source, element), spec, mode)
        }
        (_, Class::Float(target)) => {
            let spec = from.int_spec().expect("integer source");
            Ok(int_to_float(Wide::from_bytes(element, spec.signed), target))
        }
        (_, Class::Bool) => {
            let value = Wide::from_bytes(element, from.int_spec().expect("integer source").signed);
            if mode == Mode::Exact && value != Wide::ZERO && value != Wide::from_u128(1) {
                return Err(Rejection::NotBoolean);
            }
            Ok(vec![u8::from(!value.is_zero())])
        }
        (_, Class::Int(spec)) => {
            let value = Wide::from_bytes(element, from.int_spec().expect("integer source").signed);
            int_to_int(value, spec, mode)
        }
    }
}

/// The side of the dtype's range a value lies on.
fn out_of_range(value: Wide) -> Rejection {
    if value.is_negative() {
        Rejection::TooLow(value)
    } else {
        Rejection::TooHigh(value)
    }
}

fn int_to_int(value: Wide, spec: IntSpec, mode: Mode) -> Result<Vec<u8>, Rejection> {
    Ok(match mode {
        Mode::Exact if !value.fits(spec) => return Err(out_of_range(value)),
        Mode::Exact => value.to_bytes(spec),
        Mode::Truncate => value.wrapped(spec).to_bytes(spec),
        Mode::Saturate => value.clamped(spec).to_bytes(spec),
    })
}

fn float_to_bool(value: Decoded, mode: Mode) -> Result<Vec<u8>, Rejection> {
    let (truth, is_zero_or_one) = match value {
        Decoded::Nan | Decoded::Infinite { .. } => (true, false),
        Decoded::Finite {
            negative,
            significand,
            exponent,
        } => match integral_part(negative, significand, exponent) {
            Some((integer, fraction)) => (
                significand != 0,
                !fraction && (integer.is_zero() || integer == Wide::from_u128(1)),
            ),
            None => (true, false),
        },
    };

    if mode == Mode::Exact && !is_zero_or_one {
        return Err(Rejection::NotBoolean);
    }

    Ok(vec![u8::from(truth)])
}

/// Bool reads both components: true when either is nonzero (a NaN or infinity is nonzero), and
/// Exact accepts only a zero imaginary part (of either sign) beside a real part that Exact
/// accepts for a float, that is 0 or 1.
fn complex_to_bool(part: FloatFormat, element: &[u8], mode: Mode) -> Result<Vec<u8>, Rejection> {
    let width = element.len() / 2;
    let (real, imaginary) = (
        decode(part, &element[..width]),
        decode(part, &element[width..]),
    );
    let is_zero = |value: Decoded| matches!(value, Decoded::Finite { significand: 0, .. });
    let real_is_boolean = float_to_bool(real, Mode::Exact).is_ok();
    if mode == Mode::Exact && !(is_zero(imaginary) && real_is_boolean) {
        return Err(Rejection::NotBoolean);
    }

    Ok(vec![u8::from(!is_zero(real) || !is_zero(imaginary))])
}

fn float_to_int(value: Decoded, spec: IntSpec, mode: Mode) -> Result<Vec<u8>, Rejection> {
    let (min, max) = (Wide::min_of(spec), Wide::max_of(spec));
    let clamp_by_sign = |negative: bool| Ok(if negative { min } else { max }.to_bytes(spec));

    match value {
        Decoded::Nan if mode == Mode::Saturate => Ok(Wide::ZERO.to_bytes(spec)),
        Decoded::Nan => Err(Rejection::NotANumber),
        Decoded::Infinite { negative } if mode == Mode::Saturate => clamp_by_sign(negative),
        Decoded::Infinite { negative } => Err(Rejection::Infinite { negative }),
        Decoded::Finite {
            negative,
            significand,
            exponent,
        } => {
            let Some((integer, fraction)) = integral_part(negative, significand, exponent) else {
                // Beyond 2^200 on one side.
                let huge = Wide::power_of_two(200);
                return if mode == Mode::Saturate {
                    clamp_by_sign(negative)
                } else {
                    Err(out_of_range(if negative { huge.negated() } else { huge }))
                };
            };

            if mode == Mode::Exact && fraction {
                return Err(Rejection::Fraction);
            }
            if integer.fits(spec) {
                return Ok(integer.to_bytes(spec));
            }
            if mode == Mode::Saturate {
                return clamp_by_sign(integer.is_negative());
            }
            Err(out_of_range(integer))
        }
    }
}

/// `value` rounded to nearest even in `format`, as little-endian bytes (overflow is infinity).
fn int_to_float(value: Wide, format: FloatFormat) -> Vec<u8> {
    let width = ((format.precision + format.exponent_bits) as usize).div_ceil(8);
    let fraction_bits = format.precision - 1;
    let bias = (1u64 << (format.exponent_bits - 1)) - 1;
    let sign = u64::from(value.is_negative()) << (fraction_bits + format.exponent_bits);
    let value = value.magnitude();
    let length = value.bit_length();

    let bits = if length == 0 {
        0
    } else if length <= format.precision {
        let significand = low_u64(value.shifted_left(format.precision - length));
        sign | ((bias + u64::from(length) - 1) << fraction_bits)
            | (significand - (1 << fraction_bits))
    } else {
        let drop = length - format.precision;
        let mut significand = low_u64(value.shifted_right(drop));
        let half = value.magnitude_bit(drop - 1);
        let sticky = drop >= 2 && value.has_low_bits(drop - 1);
        let mut exponent = u64::from(length) - 1;

        if half && (sticky || significand & 1 == 1) {
            significand += 1;
            if significand == 1 << format.precision {
                significand >>= 1;
                exponent += 1;
            }
        }

        if exponent + bias >= (1 << format.exponent_bits) - 1 {
            sign | (((1u64 << format.exponent_bits) - 1) << fraction_bits)
        } else {
            sign | ((bias + exponent) << fraction_bits) | (significand - (1 << fraction_bits))
        }
    };

    bits.to_le_bytes()[..width].to_vec()
}

fn low_u64(value: Wide) -> u64 {
    value
        .to_bytes(IntSpec {
            bits: 64,
            signed: false,
        })
        .iter()
        .rev()
        .fold(0, |acc, byte| (acc << 8) | u64::from(*byte))
}

/// Converts every element of `raw` (row-major, `from.width()` bytes each); the error is the
/// lowest index the mode rejects.
pub(crate) fn convert_all(
    from: &Numeric,
    to: &Numeric,
    mode: Mode,
    raw: &[u8],
) -> Result<Vec<u8>, usize> {
    let mut out = Vec::with_capacity(raw.len() / from.width() * to.width());

    for (index, element) in raw.chunks_exact(from.width()).enumerate() {
        out.extend(verdict(from, to, mode, element).map_err(|_| index)?);
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
