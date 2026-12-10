//! Independent full-range argument reduction, with constants derived from Machin's identity.
//!
//! Fixed-point arithmetic has 1280 fractional bits. For atan(1/q), repeated integer
//! division gives each power with error <2 units (q>=5), and dividing by its odd
//! denominator adds <1 unit. Fewer than 300 nonzero terms, the alternating remainder
//! and Machin's factors give |pi_fixed*2^-1280-pi| <2^-1265.
//! Binary long division adds <1 unit to the reciprocal; thus our 2/pi has absolute
//! error <2^-1260. Multiplication by any finite F64 (<2^1024) gives angle error
//! <2^-235, including multiplication by pi/2. The consumer retains the wider
//! absolute radius 2^-230 as well as its relative arithmetic radius.

use std::cmp::Ordering;
use std::sync::OnceLock;

use super::super::super::ddouble::DoubleDouble;

const FRACTION_BITS: usize = 1280;
const LIMBS: usize = 22;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Integer([u64; LIMBS]);

impl Integer {
    fn power(bit: usize) -> Self {
        let mut value = Self([0; LIMBS]);
        value.0[bit / 64] = 1 << (bit % 64);

        value
    }

    fn add(self, other: Self) -> Self {
        let mut output = Self([0; LIMBS]);
        let mut carry = 0u128;

        for (index, limb) in output.0.iter_mut().enumerate() {
            let sum = u128::from(self.0[index]) + u128::from(other.0[index]) + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }

        output
    }

    fn sub(self, other: Self) -> Self {
        let mut output = Self([0; LIMBS]);
        let mut borrow = false;

        for (index, limb) in output.0.iter_mut().enumerate() {
            let (first, underflow) = self.0[index].overflowing_sub(other.0[index]);
            let (second, carried) = first.overflowing_sub(u64::from(borrow));
            *limb = second;
            borrow = underflow || carried;
        }

        output
    }

    fn mul_small(self, factor: u64) -> Self {
        let mut output = Self([0; LIMBS]);
        let mut carry = 0u128;

        for (index, limb) in output.0.iter_mut().enumerate() {
            let product = u128::from(self.0[index]) * u128::from(factor) + carry;
            *limb = product as u64;
            carry = product >> 64;
        }

        output
    }

    fn div_small(self, divisor: u64) -> Self {
        let mut output = Self([0; LIMBS]);
        let mut remainder = 0u128;

        for index in (0..LIMBS).rev() {
            let dividend = (remainder << 64) | u128::from(self.0[index]);
            output.0[index] = (dividend / u128::from(divisor)) as u64;
            remainder = dividend % u128::from(divisor);
        }

        output
    }

    fn compare(self, other: Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    #[inline]
    const fn bit(&self, position: usize) -> u64 {
        (self.0[position / 64] >> (position % 64)) & 1
    }

    fn below(mut self, position: usize) -> Self {
        self.0[position / 64] &= (1 << (position % 64)) - 1;
        self.0[(position / 64 + 1)..].fill(0);

        self
    }

    fn rounded_pair(&self, exponent: i32) -> DoubleDouble {
        let Some(index) = self.0.iter().rposition(|limb| *limb != 0) else {
            return DoubleDouble::zero();
        };
        let highest = index * 64 + 63 - self.0[index].leading_zeros() as usize;
        let first_shift = highest.saturating_sub(52);
        let first = self.extract(first_shift, highest + 1);
        let second_shift = first_shift.saturating_sub(53);
        let second = self.extract(second_shift, first_shift);

        DoubleDouble::two_sum(
            first as f64 * 2.0f64.powi(exponent + first_shift as i32),
            second as f64 * 2.0f64.powi(exponent + second_shift as i32),
        )
    }

    fn extract(&self, low: usize, high: usize) -> u64 {
        let mut value = 0;

        for bit in (low..high).rev() {
            value = (value << 1) | self.bit(bit);
        }

        value
    }
}

fn arctangent(inverse: u64) -> Integer {
    let mut power = Integer::power(FRACTION_BITS).div_small(inverse);
    let mut sum = Integer([0; LIMBS]);
    let mut index = 0u64;

    while power.0.iter().any(|limb| *limb != 0) {
        let term = power.div_small(2 * index + 1);
        sum = if index & 1 == 0 {
            sum.add(term)
        } else {
            sum.sub(term)
        };
        power = power.div_small(inverse * inverse);
        index += 1;
    }

    sum
}

fn constants() -> (Integer, DoubleDouble) {
    static CONSTANTS: OnceLock<(Integer, DoubleDouble)> = OnceLock::new();

    *CONSTANTS.get_or_init(|| {
        let half_pi = arctangent(5).mul_small(8).sub(arctangent(239).mul_small(2));
        let mut remainder = Integer::power(FRACTION_BITS);
        let mut reciprocal = Integer([0; LIMBS]);

        for position in (0..FRACTION_BITS).rev() {
            remainder = remainder.mul_small(2);

            if remainder.compare(half_pi) != Ordering::Less {
                remainder = remainder.sub(half_pi);
                reciprocal.0[position / 64] |= 1 << (position % 64);
            }
        }

        (reciprocal, half_pi.rounded_pair(-(FRACTION_BITS as i32)))
    })
}

/// Machin-derived pi/2, truncated after 106 significant bits (error below 2^-105).
#[inline]
pub(super) fn half_pi() -> DoubleDouble {
    constants().1
}

/// `(quadrant, angle)` for positive finite `input >= 0.5`, with |angle| <= pi/4.
pub(super) fn reduce(input: f64) -> (u64, DoubleDouble) {
    let (reciprocal, half_pi) = constants();
    let bits = input.to_bits();
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    let exponent = (bits >> 52) as i32 - 1075;
    let product = reciprocal.mul_small(significand);
    let fraction_bits = (FRACTION_BITS as i32 - exponent) as usize;
    let round_up = product.bit(fraction_bits - 1) == 1;
    let quadrant =
        (product.bit(fraction_bits) + 2 * product.bit(fraction_bits + 1) + u64::from(round_up)) & 3;
    let fraction = product.below(fraction_bits);
    let fraction = if round_up {
        Integer::power(fraction_bits).sub(fraction)
    } else {
        fraction
    };

    let angle = fraction.rounded_pair(-(fraction_bits as i32)).mul(half_pi);

    (quadrant, if round_up { angle.neg() } else { angle })
}

#[test]
fn machin_constants_reproduce_independently_known_leading_hex_digits() {
    let (reciprocal, half_pi) = constants();

    assert_eq!(reciprocal.0[19], 0xa2f9_836e_4e44_1529);
    assert_eq!(reciprocal.0[18], 0xfc27_57d1_f534_ddc0);
    assert_eq!(half_pi.hi().to_bits(), 0x3ff9_21fb_5444_2d18);
    // The pair truncates after 106 significant bits rather than rounding its low word.
    assert!(half_pi.lo().to_bits().abs_diff(0x3c91_a626_3314_5c07) <= 1);
}
