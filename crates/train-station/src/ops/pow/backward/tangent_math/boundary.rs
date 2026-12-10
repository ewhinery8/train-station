//! Rare tighter evaluation at F32 factor-overflow and final-zero boundaries.

const LN2: f64 = std::f64::consts::LN_2;
#[cfg(test)]
pub(super) const REFINED_ERROR: f64 = 2.0e-11;

#[inline(always)]
pub(super) fn uncertain(factor: f64, seed: f32, error: f64) -> bool {
    let threshold = f64::from_bits(1151u64 << 52) - f64::from_bits(1126u64 << 52);
    let absolute = factor.abs();
    let factor_boundary =
        absolute >= threshold * (1.0 - error) && absolute <= threshold * (1.0 + error);
    let product = absolute * f64::from(seed.abs());
    let zero_boundary = seed.is_finite()
        && product >= f64::from_bits(873u64 << 52) * (1.0 - error)
        && product <= f64::from_bits(873u64 << 52) * (1.0 + error);
    factor_boundary || zero_boundary
}

#[inline]
pub(super) fn dyadic_zero(inputs: (f32, f32, f32)) -> Option<f32> {
    let (base, exponent, seed) = inputs;
    if base <= 0.0 || !base.is_finite() || !seed.is_finite() {
        return None;
    }
    let adjusted = f64::from(exponent) - 1.0;
    if adjusted != -1.0 || adjusted + 1.0 == f64::from(exponent) {
        return None;
    }
    let product = f64::from(exponent) * f64::from(seed);
    let midpoint = f64::from_bits(873u64 << 52) * f64::from(base);
    if product.abs() != midpoint {
        return None;
    }
    // Both dyadic products are exact in F64. At |e*g|/x == half-minsub,
    // x^e is strictly above one iff e and ln(x) have the same sign.
    let correction_positive = (base > 1.0) == (exponent > 0.0) && base != 1.0;
    let sign = if product.is_sign_negative() {
        0x8000_0000
    } else {
        0
    };
    Some(f32::from_bits(sign | u32::from(correction_positive)))
}

#[cold]
#[inline(never)]
pub(super) fn refine(base: f32, exponent: f32) -> f64 {
    let bits = base.abs().to_bits();
    let fraction = bits & 0x007f_ffff;
    let biased = (bits >> 23) as i32;
    let (mut mantissa, mut integer) = if biased == 0 {
        let top = 31 - fraction.leading_zeros();
        (
            f64::from(fraction) / f64::from(1u32 << top),
            top as i32 - 149,
        )
    } else {
        (1.0 + f64::from(fraction) / 8_388_608.0, biased - 127)
    };
    if mantissa > std::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        integer += 1;
    }
    let step = (mantissa - 1.0) / (mantissa + 1.0);
    let square = step * step;
    let mut term = step;
    let mut sum = term;
    for index in 1..24 {
        term *= square;
        sum += term / f64::from(2 * index + 1);
    }
    let logarithm = f64::from(integer) * LN2 + 2.0 * sum;
    let argument = (f64::from(exponent) - 1.0) * logarithm;
    let scale_integer = super::nearest_integer(argument / LN2);
    let reduced = argument - f64::from(scale_integer) * LN2;
    let mut term = 1.0;
    let mut magnitude = 1.0;
    for index in 1..24 {
        term *= reduced / f64::from(index);
        magnitude += term;
    }
    let odd = exponent.abs() < 16_777_216.0 && (exponent as i32) & 1 != 0;
    let signed = if base.is_sign_negative() && !odd {
        -exponent
    } else {
        exponent
    };
    f64::from(signed) * magnitude * f64::from_bits(((scale_integer + 1023) as u64) << 52)
}
