//! Pow-private wide exponent derivative; exceptional inputs use the saved result.

use crate::ops::shared::lanes::{LaneMask, Lanes};
use crate::ops::shared::math::log::log2_hi_lo;

mod boundary;

const QNAN: f32 = f32::from_bits(0x7fc0_0000);
const LN2: f64 = std::f64::consts::LN_2;
const RELATIVE_ERROR: f64 = 2.1e-8;

#[inline(always)]
pub(super) fn exponent_gradient<L: Lanes>(seed: L, operands: (L, L, L)) -> L {
    const { assert!(L::WIDTH <= 32) };
    let (base, exponent, result) = operands;
    let zero = L::splat(0.0);
    let one = L::splat(1.0);
    let finite_seed = seed.abs().cmplt(L::splat(f32::INFINITY));

    if !base.cmpne(one).any() {
        return L::select(finite_seed, seed.and_u32(0x8000_0000), L::splat(QNAN));
    }

    let ordinary = base
        .cmpgt(zero)
        .and(base.cmplt(L::splat(f32::INFINITY)))
        .and(
            exponent
                .abs()
                .cmplt(L::splat(f32::INFINITY))
                .or(base.cmpeq(one)),
        )
        .and(finite_seed);

    if !ordinary.any() {
        return super::body::pow_exponent_tangent_legacy(seed, (base, exponent, result));
    }

    let missing = L::select(ordinary, zero, one).cmpne(zero);
    let active = ordinary.and(seed.cmpne(zero)).and(base.cmpne(one));

    if !active.any() {
        let signed_seed_zero = seed.and_u32(0x8000_0000);
        let mut value = L::select(
            base.cmplt(one),
            signed_seed_zero.xor_u32(0x8000_0000),
            signed_seed_zero,
        );

        if missing.any() {
            let exceptional = super::body::pow_exponent_tangent_legacy(seed, operands);
            value = L::select(missing, exceptional, value);
        }

        return value;
    }

    let logarithm = log2_hi_lo(L::select(active, base, one));
    let mut bases = [1.0f32; 32];
    let mut exponents = [0.0f32; 32];
    let mut seeds = [0.0f32; 32];
    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];

    // SAFETY: initialized buffers cover every logical lane, including pairs.
    unsafe {
        L::select(ordinary, base, one).store(bases.as_mut_ptr());
        L::select(active, exponent, zero).store(exponents.as_mut_ptr());
        L::select(ordinary, seed, zero).store(seeds.as_mut_ptr());
        logarithm.0.store(high.as_mut_ptr());
        logarithm.1.store(low.as_mut_ptr());
    }

    let mut arguments = [0.0f64; 32];
    for lane in 0..L::WIDTH {
        arguments[lane] =
            f64::from(exponents[lane]) * (f64::from(high[lane]) + f64::from(low[lane]));
    }

    let powers = powers::<L>(&arguments);
    for lane in 0..L::WIDTH {
        let logarithm = (f64::from(high[lane]) + f64::from(low[lane])) * LN2;
        let factor = powers[lane] * logarithm;
        let product = factor * f64::from(seeds[lane]);
        high[lane] = finish((bases[lane], exponents[lane], seeds[lane]), product).value();
    }

    // SAFETY: all active result slots were initialized above.
    let mut value = unsafe { L::load(high.as_ptr()) };

    if missing.any() {
        let exceptional = super::body::pow_exponent_tangent_legacy(seed, operands);
        value = L::select(missing, exceptional, value);
    }

    L::select(value.cmpne(value), L::splat(QNAN), value)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Evaluation {
    Admitted(f32),
    Unresolved(f32),
}

impl Evaluation {
    /// Unresolved values remain experimental; admission tests block acceptance.
    #[inline]
    pub(super) fn value(self) -> f32 {
        match self {
            Self::Admitted(value) | Self::Unresolved(value) => value,
        }
    }
}

#[inline(always)]
fn finish(inputs: (f32, f32, f32), approximation: f64) -> Evaluation {
    let (base, _, seed) = inputs;
    let sign = seed.to_bits() & 0x8000_0000;
    let sign = sign ^ if base < 1.0 { 0x8000_0000 } else { 0 };

    if base == 1.0 || seed == 0.0 || approximation == 0.0 {
        return Evaluation::Admitted(f32::from_bits(sign));
    }
    if boundary::uncertain(approximation, RELATIVE_ERROR) {
        return boundary::refine(inputs, approximation as f32);
    }

    Evaluation::Admitted(approximation as f32)
}

#[inline(always)]
fn powers<L: Lanes>(arguments: &[f64; 32]) -> [f64; 32] {
    let mut reduced = [0.0f64; 32];
    let mut scale = [1.0f64; 32];
    for lane in 0..L::WIDTH {
        // |ln(x)| < 2^7, nonzero |ln(x)| > 2^-25. With finite nonzero
        // Float seeds, these margins decide zero/overflow before F64 scaling.
        if arguments[lane] < -288.0 {
            scale[lane] = 0.0;
        } else if arguments[lane] > 304.0 {
            scale[lane] = f64::INFINITY;
        } else {
            let integer = super::backward::tangent_math::nearest_integer(arguments[lane]);
            reduced[lane] = (arguments[lane] - f64::from(integer)) * LN2;
            scale[lane] = f64::from_bits(((integer + 1023) as u64) << 52);
        }
    }

    let mut square = [0.0f64; 32];
    for lane in 0..L::WIDTH {
        square[lane] = reduced[lane] * reduced[lane];
    }

    let mut denominator = [0.0f64; 32];
    for lane in 0..L::WIDTH {
        let polynomial = f64::from(f32::from_bits(0xbb35_5215)) * square[lane]
            + f64::from(f32::from_bits(0x3e2a_aa8f));
        denominator[lane] = (2.0 - reduced[lane]) + square[lane] * polynomial;
    }

    for lane in 0..L::WIDTH {
        let primary = 1.0 + (2.0 * reduced[lane]) / denominator[lane];
        scale[lane] *= primary;
    }

    scale
}

#[cfg(test)]
fn evaluate_scalar(inputs: (f32, f32, f32)) -> Evaluation {
    use crate::ops::shared::lanes::F32x1;
    let (base, exponent, seed) = inputs;

    if base == 1.0 || seed == 0.0 {
        return finish(inputs, 0.0);
    }

    let (high, low) = log2_hi_lo(F32x1::splat(base));
    let logarithm =
        f64::from(f32::from_bits(high.to_bits())) + f64::from(f32::from_bits(low.to_bits()));

    let mut arguments = [0.0f64; 32];
    arguments[0] = f64::from(exponent) * logarithm;
    let factor = powers::<F32x1>(&arguments)[0] * (logarithm * LN2);

    finish(inputs, factor * f64::from(seed))
}

#[cfg(test)]
mod tests;
