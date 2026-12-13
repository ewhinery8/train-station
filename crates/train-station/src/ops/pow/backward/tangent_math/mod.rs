//! Wide base factor, with its F32 overflow class established before the seed.

use crate::ops::shared::lanes::{LaneMask, Lanes};
use crate::ops::shared::math::log::log2_hi_lo;

mod boundary;

const LN2: f64 = std::f64::consts::LN_2;
const RELATIVE_ERROR: f64 = 2.1e-8;

#[inline(always)]
pub(in crate::ops::pow) fn base_gradient<L: Lanes>(seed: L, base: L, exponent: L) -> L {
    const { assert!(L::WIDTH <= 32) };
    let zero = L::splat(0.0);
    let one = L::splat(1.0);

    if !exponent.cmpne(zero).any() {
        return zero;
    }
    if !exponent.cmpne(one).any() {
        return crate::ops::pow::body::canonical_lanes(seed);
    }
    if !base.cmpne(one).any() {
        return unit_gradient(seed, exponent);
    }

    let finite_exponent = exponent.abs().cmplt(L::splat(f32::INFINITY));
    let ordinary = base
        .abs()
        .cmpgt(zero)
        .and(base.abs().cmplt(L::splat(f32::INFINITY)))
        .and(finite_exponent)
        .and(base.cmpge(zero).or(exponent.cmpeq(exponent.trunc())));

    let logarithm = log2_hi_lo(L::select(ordinary, base.abs(), one));

    let mut bases = [0.0f32; 32];
    let mut exponents = [0.0f32; 32];
    let mut seeds = [0.0f32; 32];
    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];

    // SAFETY: the initialized arrays cover every logical lane, including pairs.
    unsafe {
        L::select(ordinary, base, one).store(bases.as_mut_ptr());
        L::select(ordinary, exponent, one).store(exponents.as_mut_ptr());
        L::select(ordinary, seed, zero).store(seeds.as_mut_ptr());
        logarithm.0.store(high.as_mut_ptr());
        logarithm.1.store(low.as_mut_ptr());
    }

    let mut arguments = [0.0f64; 32];
    for lane in 0..L::WIDTH {
        let adjusted = f64::from(exponents[lane]) - 1.0;
        arguments[lane] = adjusted * (f64::from(high[lane]) + f64::from(low[lane]));
    }

    let powers = powers::<L>(&arguments);
    for lane in 0..L::WIDTH {
        let factor = factor_sign(bases[lane], exponents[lane]) * powers[lane];
        let exact = exact_factor(bases[lane], exponents[lane], arguments[lane]);
        let (factor, error) = exact.map_or((factor, RELATIVE_ERROR), |factor| (factor, 0.0));
        high[lane] = finish((bases[lane], exponents[lane], seeds[lane]), (factor, error));
    }

    // SAFETY: all active output slots were initialized above.
    let wide = unsafe { L::load(high.as_ptr()) };
    let mut value = wide;

    // Exceptional lanes retain the existing C99 and nonfinite-seed route.
    let missing = L::select(ordinary, zero, one).cmpne(zero);
    if missing.any() {
        let power = crate::ops::pow::body::pow_lanes(base, exponent.sub(one));

        // Large finite F32 integers are even, so the exact adjusted exponent
        // is odd. This also determines signs at -0 and -Inf.
        let negative_special = base
            .shr_u32(31)
            .i32_bits_to_f32()
            .cmpne(zero)
            .and(
                base.abs()
                    .cmpeq(zero)
                    .or(base.abs().cmpeq(L::splat(f32::INFINITY))),
            )
            .and(finite_exponent)
            .and(exponent.abs().cmpge(L::splat(16_777_216.0)));
        let power = L::select(negative_special, power.abs().neg(), power);
        value = L::select(missing, exponent.mul(power).mul(seed), value);
    }
    value = L::select(exponent.cmpeq(zero), zero, value);

    crate::ops::pow::body::canonical_lanes(value)
}

#[inline(always)]
fn unit_gradient<L: Lanes>(seed: L, exponent: L) -> L {
    let mut seeds = [0.0f32; 32];
    let mut exponents = [0.0f32; 32];

    // SAFETY: base_gradient established the width bound; both arrays are initialized.
    unsafe {
        seed.store(seeds.as_mut_ptr());
        exponent.store(exponents.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let value = if exponents[lane] == 0.0 {
            0.0
        } else if seeds[lane].is_finite() && exponents[lane].is_finite() {
            (f64::from(seeds[lane]) * f64::from(exponents[lane])) as f32
        } else {
            seeds[lane] * exponents[lane]
        };
        seeds[lane] = crate::ops::pow::body::canonical(value);
    }

    // SAFETY: every active output slot was initialized above.
    unsafe { L::load(seeds.as_ptr()) }
}

#[inline(always)]
fn powers<L: Lanes>(arguments: &[f64; 32]) -> [f64; 32] {
    let mut reduced = [0.0f64; 32];
    let mut scale = [1.0f64; 32];
    for lane in 0..L::WIDTH {
        // Margins are wider than the argument enclosure. No integer encoding
        // is attempted for an exceptional or already decisive argument.
        if arguments[lane] < -408.0 {
            scale[lane] = 0.0;
        } else if arguments[lane] > 279.0 {
            scale[lane] = f64::INFINITY;
        } else if arguments[lane].is_finite() {
            let integer = nearest_integer(arguments[lane]);
            reduced[lane] = (arguments[lane] - f64::from(integer)) * LN2;
            scale[lane] = f64::from_bits(((integer + 1023) as u64) << 52);
        }
    }

    let mut denominator = [0.0f64; 32];
    for lane in 0..L::WIDTH {
        denominator[lane] = reduced[lane] * reduced[lane];
    }

    for lane in 0..L::WIDTH {
        let polynomial = f64::from(f32::from_bits(0xbb35_5215)) * denominator[lane]
            + f64::from(f32::from_bits(0x3e2a_aa8f));
        denominator[lane] = (2.0 - reduced[lane]) + denominator[lane] * polynomial;
    }

    for lane in 0..L::WIDTH {
        let primary = 1.0 + (2.0 * reduced[lane]) / denominator[lane];
        scale[lane] *= primary;
    }

    scale
}

#[inline(always)]
pub(in crate::ops::pow) fn nearest_integer(value: f64) -> i32 {
    let integer = value as i32;
    let fraction = value - f64::from(integer);
    let odd = integer & 1 != 0;

    if fraction > 0.5 || (fraction == 0.5 && odd) {
        integer + 1
    } else if fraction < -0.5 || (fraction == -0.5 && odd) {
        integer - 1
    } else {
        integer
    }
}

#[inline(always)]
fn factor_sign(base: f32, exponent: f32) -> f64 {
    let odd = exponent.abs() < 16_777_216.0 && (exponent as i32) & 1 != 0;
    let factor = f64::from(exponent);

    if base.is_sign_negative() && !odd {
        -factor
    } else {
        factor
    }
}

#[inline(always)]
fn exact_factor(base: f32, exponent: f32, argument: f64) -> Option<f64> {
    let absolute = base.abs();
    if absolute == 1.0 {
        return Some(factor_sign(base, exponent));
    }
    if exponent == 2.0 {
        return Some(2.0 * f64::from(base));
    }

    let bits = absolute.to_bits();
    let power_of_two = if bits >= 0x0080_0000 {
        bits & 0x007f_ffff == 0 && absolute.is_finite()
    } else {
        bits.is_power_of_two()
    };
    let adjusted = f64::from(exponent) - 1.0;

    if power_of_two
        && adjusted + 1.0 == f64::from(exponent)
        && (-408.0..=279.0).contains(&argument)
        && argument == argument.trunc()
    {
        let scale = f64::from_bits(((argument as i32 + 1023) as u64) << 52);
        return Some(factor_sign(base, exponent) * scale);
    }

    None
}

#[inline(always)]
fn finish(inputs: (f32, f32, f32), approximation: (f64, f64)) -> f32 {
    let (base, exponent, seed) = inputs;
    let (mut factor, error) = approximation;

    if error != 0.0 && boundary::uncertain(factor, seed, error) {
        if let Some(value) = boundary::dyadic_zero(inputs) {
            return value;
        }
        factor = boundary::refine(base, exponent);
    }

    let rounded = factor as f32;
    if rounded.is_infinite() || !seed.is_finite() {
        rounded * seed
    } else {
        (factor * f64::from(seed)) as f32
    }
}

#[cfg(test)]
mod tests;
