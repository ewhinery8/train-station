//! Deterministic F64 value generators for the F64 matrix.
//!
//! Every ordinary generator draws full 53-bit mantissas, so an operand, a result or a
//! partial sum that passes through F32 anywhere is changed (an F32 round trip of a
//! random F64 differs with probability `1 - 2^-29`).

/// SplitMix64: a small deterministic stream, independent of the library under test.
#[derive(Clone, Debug)]
pub(super) struct Stream(u64);

impl Stream {
    pub(super) fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(0xd1b5_4a32_d192_ed03),
        )
    }

    fn next_bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `[low, high)` magnitude with a random sign and a full random mantissa.
    pub(super) fn signed(&mut self, low: f64, high: f64) -> f64 {
        let unit = (self.next_bits() >> 11) as f64 / (1u64 << 53) as f64;
        let magnitude = low + (high - low) * unit;
        // Force the low mantissa bits so the value is never an F32 value.
        let value = f64::from_bits(magnitude.to_bits() | 1);

        if self.next_bits() & 1 == 0 {
            value
        } else {
            -value
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn vector(&mut self, count: usize, low: f64, high: f64) -> Vec<f64> {
        (0..count).map(|_| self.signed(low, high)).collect()
    }
}

/// Ordinary operand values: magnitudes in `[0.5, 4)`, never zero.
pub(super) fn ordinary(count: usize, seed: u64) -> Vec<f64> {
    Stream::new(seed).vector(count, 0.5, 4.0)
}

/// The reduction input of `count` elements: magnitudes in `[0.25, 2)`.
pub(super) fn reduction(count: usize, seed: u64) -> Vec<f64> {
    Stream::new(seed).vector(count, 0.25, 2.0)
}

/// Gradient seed values.
pub(super) fn seeds(count: usize, seed: u64) -> Vec<f64> {
    Stream::new(seed ^ 0x5eed).vector(count, 0.25, 3.0)
}

/// Pairs whose sums and products are not representable in F32 and whose F64 results
/// differ from the F32 results, with a tiny addend that F32 would drop entirely.
pub(super) fn collapsing_pair() -> (Vec<f64>, Vec<f64>) {
    let tiny = 2.0f64.powi(-33);
    (
        vec![1.0 + tiny, -2.0 - 3.0 * tiny, 0.5 + tiny, 3.0],
        vec![tiny, 2.0, -0.5, 1.0 + tiny],
    )
}

/// Quiet and signaling NaN patterns with payloads, signs, infinities and zeros.
pub(super) fn non_finite_left() -> Vec<f64> {
    [
        0x7ff8_0000_0000_0123u64,
        0xfff8_0000_0000_0123,
        0x7ff0_0000_0000_0001,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
    ]
    .map(f64::from_bits)
    .to_vec()
}

pub(super) fn non_finite_right() -> Vec<f64> {
    [
        0x7ff0_0000_0000_5678u64,
        0x7ff8_0000_0000_5678,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
    ]
    .map(f64::from_bits)
    .to_vec()
}

/// Subnormal and tiny operands: results land in and next to the subnormal range.
pub(super) fn subnormal_left() -> Vec<f64> {
    [
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE / 2.0,
        5e-324,
        -5e-324,
        3.0 * 5e-324,
        1.5e-310,
    ]
    .to_vec()
}

pub(super) fn subnormal_right() -> Vec<f64> {
    [
        -f64::MIN_POSITIVE / 2.0,
        f64::MIN_POSITIVE / 4.0,
        5e-324,
        5e-324,
        0.5,
        2.0,
    ]
    .to_vec()
}

/// Overflow operands: sums and products pass `f64::MAX`.
pub(super) fn overflow_left() -> Vec<f64> {
    vec![1.7e308, -1.7e308, 1.0e200, 1.0e300, f64::MAX]
}

pub(super) fn overflow_right() -> Vec<f64> {
    vec![1.7e308, -1.7e308, 1.0e200, 1.0e-100, f64::MAX]
}

/// Element counts around the lane widths 1/2/4/8 and the 512-element (4096-byte) tile.
pub(super) const WIDTHS: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17];
pub(super) const TILE_WIDTHS: &[usize] = &[31, 33, 511, 512, 513, 1023, 1025];
/// Large enough that the pooled schedules (2 and 4 workers) are legal for two operands
/// (the F32 matrix admits team4 at 65536 elements of 4 bytes; F64 doubles the bytes).
pub(super) const TEAM_ELEMENTS: usize = 1 << 17;
/// Gradient fixtures: the backward bytes still admit the 4-worker schedule.
pub(super) const TEAM_GRAD_ELEMENTS: usize = 1 << 16;

#[cfg(test)]
mod tests;
