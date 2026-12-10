//! Exact half codecs and the three rounding hypotheses that classify native `div_floor`
//! observations of F16/BF16. The hypotheses are readings of PyTorch v2.14.0
//! `div_floor_floating` and `div_floor_floating_vec`, not an oracle: they only label what the
//! native probe observes.

/// A half format: IEEE binary16 or bfloat16.
#[derive(Clone, Copy, Debug)]
pub(super) struct Format {
    pub(super) name: &'static str,
    pub(super) brain: bool,
}

pub(super) const FORMATS: [Format; 2] = [
    Format {
        name: "f16",
        brain: false,
    },
    Format {
        name: "bf16",
        brain: true,
    },
];

impl Format {
    /// The nearest half bits of `value`, ties to even.
    pub(super) fn narrow(self, value: f32) -> u16 {
        let bits = value.to_bits();
        if value.is_nan() {
            return if self.brain { 0x7fc0 } else { 0x7e00 } | ((bits >> 16) & 0x8000) as u16;
        }
        if self.brain {
            return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        }

        let sign = ((bits >> 16) & 0x8000) as u16;
        let magnitude = bits & 0x7fff_ffff;
        if magnitude >= 0x477f_f000 {
            return sign | 0x7c00;
        }
        if magnitude < 0x3880_0000 {
            // Subnormal half: shift the 24-bit significand to the 2^-24 unit.
            if magnitude <= 0x3300_0000 {
                return sign;
            }
            let shift = 126 - (magnitude >> 23);
            let significand = (magnitude & 0x007f_ffff) | 0x0080_0000;
            let kept = significand >> shift;
            let remainder = significand & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            let carry = remainder > halfway || (remainder == halfway && kept & 1 == 1);

            return sign | (kept + u32::from(carry)) as u16;
        }
        let rebased = magnitude - 0x3800_0000;
        let kept = rebased >> 13;
        let remainder = rebased & 0x1fff;
        let carry = remainder > 0x1000 || (remainder == 0x1000 && kept & 1 == 1);

        sign | (kept + u32::from(carry)) as u16
    }

    /// The exact value of half `bits`.
    pub(super) fn widen(self, bits: u16) -> f32 {
        if self.brain {
            return f32::from_bits(u32::from(bits) << 16);
        }
        let magnitude = match (bits >> 10) & 0x1f {
            0 => f32::from(bits & 0x3ff) * 2f32.powi(-24),
            0x1f if bits & 0x3ff == 0 => f32::INFINITY,
            0x1f => f32::NAN,
            exponent => {
                (1.0 + f32::from(bits & 0x3ff) / 1024.0) * 2f32.powi(i32::from(exponent) - 15)
            }
        };

        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// `value` rounded to a half and widened again: one vector-lane half operation result.
    pub(super) fn round(self, value: f32) -> f32 {
        self.widen(self.narrow(value))
    }

    /// Half bits of the largest finite value.
    pub(super) const fn maximum(self) -> u16 {
        if self.brain { 0x7f7f } else { 0x7bff }
    }

    /// Element bytes of the half values `values` (each narrowed once).
    pub(super) fn bytes(self, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| self.narrow(value).to_le_bytes())
            .collect()
    }
}

/// `c10::div_floor_floating<float>` of ATen (`c10/util/generic_math.h`).
fn floor_quotient(dividend: f32, divisor: f32) -> f32 {
    if divisor == 0.0 {
        return dividend / divisor;
    }
    let remainder = dividend % divisor;
    let mut quotient = (dividend - remainder) / divisor;
    if remainder != 0.0 && (divisor < 0.0) != (remainder < 0.0) {
        quotient -= 1.0;
    }
    if quotient == 0.0 {
        return 0.0f32.copysign(dividend / divisor);
    }
    let floor = quotient.floor();

    floor + f32::from(u8::from(quotient - floor > 0.5))
}

/// Hypothesis S: the single-element lane, one F32 quotient and one narrowing.
fn single_element_bits(format: Format, dividend: f32, divisor: f32) -> u16 {
    format.narrow(floor_quotient(dividend, divisor))
}

/// Hypothesis T: the half-typed scalar body. `fmod`, `(a - mod) / b` and `div - 1` are F32
/// (a half converts to float for `std::fmod` and the `Half`-with-`float` operators); the floor is
/// stored to a half, so its `+ 1` adjustment rounds to half; a zero divisor is a half `a / b`.
fn tail_bits(format: Format, dividend: f32, divisor: f32) -> u16 {
    if divisor == 0.0 {
        return format.narrow(dividend / divisor);
    }
    let remainder = dividend % divisor;
    let mut quotient = (dividend - remainder) / divisor;
    if remainder != 0.0 && (divisor < 0.0) != (remainder < 0.0) {
        quotient -= 1.0;
    }
    if quotient == 0.0 {
        return format.narrow(0.0f32.copysign(dividend / divisor));
    }
    let mut floor = format.narrow(quotient.floor());
    if quotient - format.widen(floor) > 0.5 {
        floor = format.narrow(format.widen(floor) + 1.0);
    }

    floor
}

/// Hypothesis V: `div_floor_floating_vec<Vectorized<half>>`, every vector operation returning a
/// half (`Vectorized<half>` widens, computes in F32 and narrows per operation).
fn vector_bits(format: Format, dividend: f32, divisor: f32) -> u16 {
    let round = |value: f32| format.round(value);
    let basic = round(dividend / divisor);
    let remainder = round(dividend % divisor);
    let floor_source = if basic.is_infinite() && !dividend.is_infinite() {
        dividend
    } else {
        round(dividend - remainder)
    };
    let mut quotient = round(floor_source / divisor);
    if remainder != 0.0 && ((divisor < 0.0) ^ (remainder < 0.0)) {
        quotient = round(quotient - 1.0);
    }
    let mut floor = quotient.floor();
    if round(quotient - floor) > 0.5 {
        floor = round(floor + 1.0);
    }
    if quotient == 0.0 {
        floor = 0.0f32.copysign(basic);
    }
    if divisor == 0.0 {
        floor = basic;
    }

    format.narrow(floor)
}

/// The three hypothesis bodies in `mask` bit order.
pub(super) const MODELS: [fn(Format, f32, f32) -> u16; 3] =
    [single_element_bits, tail_bits, vector_bits];

/// The half codec used to model the hypotheses is exact: every finite half bit pattern survives a
/// round trip and ties go to even.
#[test]
fn half_codec_round_trips_every_finite_pattern_and_ties_to_even() {
    for format in FORMATS {
        let infinity = if format.brain { 0x7f80 } else { 0x7c00 };
        for bits in (0..infinity).chain(0x8000..0x8000 + infinity) {
            assert_eq!(
                format.narrow(format.widen(bits)),
                bits,
                "{format:?} {bits:#x}"
            );
        }
        // Halfway between 1 and its successor rounds to the even 1; above it rounds up.
        let successor = format.widen(format.narrow(1.0) + 1);
        let halfway = (1.0 + successor) / 2.0;
        assert_eq!(format.narrow(halfway), format.narrow(1.0));
        assert_eq!(
            format.narrow(f32::from_bits(halfway.to_bits() + 1)),
            format.narrow(1.0) + 1
        );
        assert_eq!(format.narrow(f32::INFINITY), infinity);
        assert_eq!(format.narrow(-0.0), 0x8000);
    }
}
