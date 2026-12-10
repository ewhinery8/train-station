//! Exact integer arithmetic for the integer oracle: signed magnitude on four 64-bit limbs.
//!
//! Nothing here uses the library's wrapping operations or a floating-point constant. A modular
//! result is the exact value reduced to the dtype's bits and re-signed by two's complement, so
//! an overflow in the library cannot reach the expectation. Four limbs hold any product of two
//! 128-bit operands.

use std::cmp::Ordering;

/// Width and signedness of one integer dtype (Bool is an unsigned dtype of one value bit).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct IntSpec {
    pub bits: u32,
    pub signed: bool,
}

/// An exact integer of at most 256 magnitude bits. Zero is never negative.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Wide {
    negative: bool,
    limbs: [u64; 4],
}

type Limbs = [u64; 4];

fn magnitude_compare(left: &Limbs, right: &Limbs) -> Ordering {
    for index in (0..4).rev() {
        match left[index].cmp(&right[index]) {
            Ordering::Equal => {}
            other => return other,
        }
    }

    Ordering::Equal
}

fn magnitude_add(left: &Limbs, right: &Limbs) -> Limbs {
    let mut out = [0u64; 4];
    let mut carry = 0u128;

    for (index, slot) in out.iter_mut().enumerate() {
        let sum = u128::from(left[index]) + u128::from(right[index]) + carry;
        *slot = sum as u64;
        carry = sum >> 64;
    }

    assert_eq!(carry, 0, "Wide magnitude overflow");

    out
}

/// `left - right` for `left >= right`.
fn magnitude_sub(left: &Limbs, right: &Limbs) -> Limbs {
    let mut out = [0u64; 4];
    let mut borrow = 0u128;

    for (index, slot) in out.iter_mut().enumerate() {
        let minuend = u128::from(left[index]);
        let subtrahend = u128::from(right[index]) + borrow;
        if minuend >= subtrahend {
            *slot = (minuend - subtrahend) as u64;
            borrow = 0;
        } else {
            *slot = ((minuend + (1u128 << 64)) - subtrahend) as u64;
            borrow = 1;
        }
    }

    assert_eq!(borrow, 0, "magnitude_sub needs left >= right");

    out
}

fn magnitude_shift_left(value: &Limbs, shift: u32) -> Limbs {
    let (words, bits) = ((shift / 64) as usize, shift % 64);
    let mut out = [0u64; 4];

    for (index, slot) in out.iter_mut().enumerate().skip(words) {
        let source = index - words;
        *slot |= value[source] << bits;
        if bits != 0 && source > 0 {
            *slot |= value[source - 1] >> (64 - bits);
        }
    }

    let back = magnitude_shift_right(&out, shift);

    assert_eq!(&back, value, "Wide shift overflow");

    out
}

/// `value * 2` for a magnitude below 2^255 (long division keeps its fmod below the divisor).
fn magnitude_shift_left_unchecked(value: &Limbs) -> Limbs {
    let mut out = [0u64; 4];

    for index in 0..4 {
        out[index] = value[index] << 1;
        if index > 0 {
            out[index] |= value[index - 1] >> 63;
        }
    }

    out
}

fn magnitude_shift_right(value: &Limbs, shift: u32) -> Limbs {
    let (words, bits) = ((shift / 64) as usize, shift % 64);
    let mut out = [0u64; 4];

    for (index, slot) in out.iter_mut().enumerate() {
        let source = index + words;
        if source >= 4 {
            continue;
        }
        *slot |= value[source] >> bits;
        if bits != 0 && source + 1 < 4 {
            *slot |= value[source + 1] << (64 - bits);
        }
    }

    out
}

impl Wide {
    pub(crate) const ZERO: Self = Self {
        negative: false,
        limbs: [0; 4],
    };

    fn new(negative: bool, limbs: Limbs) -> Self {
        let zero = limbs == [0; 4];

        Self {
            negative: negative && !zero,
            limbs,
        }
    }

    pub(crate) fn from_u128(value: u128) -> Self {
        Self::new(false, [value as u64, (value >> 64) as u64, 0, 0])
    }

    pub(crate) fn from_i128(value: i128) -> Self {
        let magnitude = value.unsigned_abs();
        Self::new(
            value < 0,
            [magnitude as u64, (magnitude >> 64) as u64, 0, 0],
        )
    }

    /// 2^`exponent`.
    pub(crate) fn power_of_two(exponent: u32) -> Self {
        Self::new(false, magnitude_shift_left(&[1, 0, 0, 0], exponent))
    }

    #[inline]
    pub(crate) fn is_zero(&self) -> bool {
        self.limbs == [0; 4]
    }

    #[inline]
    pub(crate) fn is_negative(&self) -> bool {
        self.negative
    }

    /// Bits of the magnitude (0 for zero).
    pub(crate) fn bit_length(&self) -> u32 {
        for index in (0..4).rev() {
            if self.limbs[index] != 0 {
                return index as u32 * 64 + (64 - self.limbs[index].leading_zeros());
            }
        }

        0
    }

    pub(crate) fn magnitude(self) -> Self {
        Self::new(false, self.limbs)
    }

    pub(crate) fn negated(self) -> Self {
        Self::new(!self.negative, self.limbs)
    }

    /// `self * 2^shift`.
    pub(crate) fn shifted_left(self, shift: u32) -> Self {
        Self::new(self.negative, magnitude_shift_left(&self.limbs, shift))
    }

    /// The magnitude shifted right (the integer part of `|self| / 2^shift`), sign kept.
    pub(crate) fn shifted_right(self, shift: u32) -> Self {
        Self::new(self.negative, magnitude_shift_right(&self.limbs, shift))
    }

    /// Whether any of the low `count` magnitude bits is set.
    pub(crate) fn has_low_bits(&self, count: u32) -> bool {
        if count == 0 {
            return false;
        }

        let mask = magnitude_sub(&magnitude_shift_left(&[1, 0, 0, 0], count), &[1, 0, 0, 0]);
        (0..4).any(|index| self.limbs[index] & mask[index] != 0)
    }

    /// The magnitude's bit `index`.
    pub(crate) fn magnitude_bit(&self, index: u32) -> bool {
        index < 256 && (self.limbs[(index / 64) as usize] >> (index % 64)) & 1 == 1
    }

    pub(crate) fn add(self, other: Self) -> Self {
        if self.negative == other.negative {
            return Self::new(self.negative, magnitude_add(&self.limbs, &other.limbs));
        }

        match magnitude_compare(&self.limbs, &other.limbs) {
            Ordering::Less => Self::new(other.negative, magnitude_sub(&other.limbs, &self.limbs)),
            _ => Self::new(self.negative, magnitude_sub(&self.limbs, &other.limbs)),
        }
    }

    pub(crate) fn sub(self, other: Self) -> Self {
        self.add(other.negated())
    }

    #[cfg_attr(not(test), allow(dead_code))] // the arithmetic families multiply
    pub(crate) fn mul(self, other: Self) -> Self {
        let mut out = [0u64; 8];

        for left in 0..4 {
            let mut carry = 0u128;

            for right in 0..4 {
                let cell = u128::from(self.limbs[left]) * u128::from(other.limbs[right])
                    + u128::from(out[left + right])
                    + carry;
                out[left + right] = cell as u64;
                carry = cell >> 64;
            }

            out[left + 4] = carry as u64;
        }

        assert!(
            out[4..].iter().all(|limb| *limb == 0),
            "Wide product overflow"
        );

        Self::new(
            self.negative != other.negative,
            [out[0], out[1], out[2], out[3]],
        )
    }

    /// The truncating quotient and the fmod (sign of the dividend) of `self / divisor`,
    /// by binary long division on the magnitudes. `divisor` is nonzero.
    pub(crate) fn divmod(self, divisor: Self) -> (Self, Self) {
        assert!(!divisor.is_zero(), "Wide division by zero");

        let mut quotient = [0u64; 4];
        let mut fmod = [0u64; 4];

        for bit in (0..256u32).rev() {
            fmod = magnitude_shift_left_unchecked(&fmod);
            if self.magnitude_bit(bit) {
                fmod[0] |= 1;
            }

            if magnitude_compare(&fmod, &divisor.limbs) != Ordering::Less {
                fmod = magnitude_sub(&fmod, &divisor.limbs);
                quotient[(bit / 64) as usize] |= 1 << (bit % 64);
            }
        }

        (
            Self::new(self.negative != divisor.negative, quotient),
            Self::new(self.negative, fmod),
        )
    }

    /// The value of little-endian `bytes` read as a two's-complement or unsigned integer.
    pub(crate) fn from_bytes(bytes: &[u8], signed: bool) -> Self {
        let mut limbs = [0u64; 4];

        for (index, byte) in bytes.iter().enumerate() {
            limbs[index / 8] |= u64::from(*byte) << ((index % 8) * 8);
        }

        let bits = bytes.len() as u32 * 8;
        let raw = Self::new(false, limbs);

        if signed && raw.magnitude_bit(bits - 1) {
            raw.sub(Self::power_of_two(bits))
        } else {
            raw
        }
    }

    /// The value reduced modulo 2^bits (two's complement), as `spec.bits / 8` little-endian bytes.
    pub(crate) fn to_bytes(self, spec: IntSpec) -> Vec<u8> {
        let modulus = Self::power_of_two(spec.bits.max(8));
        let mut limbs = self.limbs;

        // Keep the low bits of the magnitude.
        let kept = magnitude_sub(&modulus.limbs, &[1, 0, 0, 0]);

        for index in 0..4 {
            limbs[index] &= kept[index];
        }

        if self.negative && limbs != [0; 4] {
            limbs = magnitude_sub(&modulus.limbs, &limbs);
        }

        (0..spec.bits.max(8) / 8)
            .map(|index| (limbs[(index / 8) as usize] >> ((index % 8) * 8)) as u8)
            .collect()
    }

    /// The least value of the dtype.
    pub(crate) fn min_of(spec: IntSpec) -> Self {
        if spec.signed {
            Self::power_of_two(spec.bits - 1).negated()
        } else {
            Self::ZERO
        }
    }

    /// The greatest value of the dtype.
    pub(crate) fn max_of(spec: IntSpec) -> Self {
        let top = if spec.signed {
            spec.bits - 1
        } else {
            spec.bits
        };

        Self::power_of_two(top).sub(Self::from_u128(1))
    }

    pub(crate) fn fits(&self, spec: IntSpec) -> bool {
        *self >= Self::min_of(spec) && *self <= Self::max_of(spec)
    }

    pub(crate) fn clamped(self, spec: IntSpec) -> Self {
        self.max(Self::min_of(spec)).min(Self::max_of(spec))
    }

    /// The value reduced into the dtype's range by two's complement wrap.
    pub(crate) fn wrapped(self, spec: IntSpec) -> Self {
        Self::from_bytes(&self.to_bytes(spec), spec.signed)
    }
}

impl Ord for Wide {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.negative, other.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => magnitude_compare(&self.limbs, &other.limbs),
            (true, true) => magnitude_compare(&other.limbs, &self.limbs),
        }
    }
}

impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests;
