//! Frozen v1 numeric-domain leaves for matched candidate/reference timing.

use super::TimingPattern;

impl TimingPattern {
    /// Versioned, untimed F32 leaf generator shared by both timing workers.
    #[inline]
    pub(crate) fn input_value(self, operand: usize, index: usize) -> f32 {
        let lane = index % 8;
        let dividend = operand == 0;
        match self {
            Self::PowVaried | Self::PowInteger | Self::PowRange | Self::PowSpecial => {
                power_input(self, dividend, index)
            }
            Self::FmodHuge => huge_fmod_input(dividend, index),
            Self::FmodMixed8 if lane == 7 => huge_fmod_input(dividend, index),
            Self::FmodMixed128 if index % 128 == 127 => huge_fmod_input(dividend, index),
            Self::FmodVaried | Self::FmodMixed8 | Self::FmodMixed128 => {
                if dividend {
                    [-31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75][lane]
                } else {
                    [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3][lane]
                }
            }
            Self::FmodSubnormal => {
                let bits = if dividend {
                    [1, 2, 3, 7, 8, 16, 31, 63][lane]
                } else {
                    [1, 3, 2, 5, 7, 2, 3, 11][lane]
                };
                f32::from_bits(
                    bits | if lane.is_multiple_of(2) {
                        0
                    } else {
                        0x8000_0000
                    },
                )
            }
            Self::FmodSpecial => f32::from_bits(if dividend {
                [
                    0x7fc0_0123,
                    0x3f80_0000,
                    0x7f80_0000,
                    0xff80_0000,
                    0,
                    0x8000_0000,
                    0x3f80_0000,
                    0xbf80_0000,
                ][lane]
            } else {
                [
                    0x4040_0000,
                    0xffc0_5678,
                    0x4040_0000,
                    0x7f80_0000,
                    0x7f80_0000,
                    0xff80_0000,
                    0x7f80_0000,
                    0x7f80_0000,
                ][lane]
            }),
            _ => 1.0,
        }
    }

    /// Existing layout patterns retain unit leaves; value patterns use generator v1.
    #[inline]
    pub(crate) const fn has_value_pattern(self) -> bool {
        self as u8 >= Self::PowVaried as u8 && (self as u8) < Self::SelectIndex as u8
    }

    /// Full generator period recorded as literal bits in each fixture artifact.
    #[inline]
    pub(crate) const fn input_period(self) -> usize {
        match self {
            Self::PowRange => 16,
            Self::FmodHuge => 2,
            Self::FmodMixed128 => 128,
            _ if self.has_value_pattern() => 8,
            _ => 1,
        }
    }

    #[inline]
    pub(crate) fn supports_operation(self, operation: &str) -> bool {
        if self == Self::ConvChannelsLast {
            return operation == "conv2d";
        }
        if self.is_select() {
            self.select_leaves(operation).is_some()
        } else if !self.has_value_pattern() {
            true
        } else if (self as u8) < Self::FmodVaried as u8 {
            matches!(operation, "pow" | "pow_scalar")
        } else {
            matches!(operation, "fmod" | "remainder" | "div_floor")
        }
    }
}

#[inline]
fn huge_fmod_input(dividend: bool, index: usize) -> f32 {
    let magnitude = if dividend { 0x7f7f_ffff } else { 1 };
    f32::from_bits(
        magnitude
            | if index.is_multiple_of(2) {
                0
            } else {
                0x8000_0000
            },
    )
}

fn power_input(pattern: TimingPattern, dividend: bool, index: usize) -> f32 {
    let lane = index % 8;
    match pattern {
        TimingPattern::PowVaried => {
            let values = if dividend {
                [0.125, 0.25, 0.5, 0.75, 1.125, 1.5, 2.0, 4.0]
            } else {
                [-2.25, -1.5, -0.75, 0.0, 0.5, 1.25, 2.5, 3.75]
            };
            values[lane]
        }
        TimingPattern::PowInteger => {
            let values = if dividend {
                [-3.0, -2.0, -0.5, 0.5, 1.5, 2.0, 3.0, 5.0]
            } else {
                [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
            };
            values[lane]
        }
        TimingPattern::PowRange => {
            if dividend {
                f32::from_bits(
                    [
                        1,
                        0x007f_ffff,
                        0x0080_0000,
                        0x1f80_0000,
                        0x5f80_0000,
                        0x7f7f_ffff,
                        0x3f00_0000,
                        0x4000_0000,
                        0x3f80_0001,
                        0x3f7f_ffff,
                        0x4f80_0000,
                        0x2f80_0000,
                        0xff7f_ffff,
                        0x0080_0000,
                        0x3f80_0000,
                        0x3f80_0000,
                    ][index % 16],
                )
            } else {
                [
                    0.5,
                    1.25,
                    2.0,
                    -2.0,
                    2.5,
                    -3.0,
                    149.0,
                    -149.0,
                    8_388_608.0,
                    -8_388_608.0,
                    -4.0,
                    4.0,
                    3.0,
                    -0.5,
                    0.0,
                    1.0,
                ][index % 16]
            }
        }
        TimingPattern::PowSpecial => {
            if dividend {
                f32::from_bits(
                    [
                        0x8000_0000,
                        0,
                        0xbf80_0000,
                        0x3f80_0000,
                        0x7f80_0000,
                        0xff80_0000,
                        0x7fc0_0123,
                        1,
                    ][lane],
                )
            } else {
                [
                    -3.0,
                    0.0,
                    0.5,
                    f32::from_bits(0xffc0_5678),
                    2.0,
                    3.0,
                    0.0,
                    0.5,
                ][lane]
            }
        }
        _ => unreachable!("only power value patterns use this helper"),
    }
}

/// Positive varied integer leaves: arithmetic is value independent; divisors and counts remain valid.
#[inline]
pub(super) fn integer_input_value(operand: usize, index: usize) -> i32 {
    if operand == 0 {
        (index % 17 + 1) as i32
    } else {
        (index % 3 + 1) as i32
    }
}
